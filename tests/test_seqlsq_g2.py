"""--seq_stream_weight g2: post-BN (g^2-weighted) residual-stream refit, src/utils/seqlsq.py."""
import copy

import numpy as np
import torch

from experiments.aggregate_results import seq_config_name
from src.models.registry import build_model
from src.utils.seqlsq import _block_of, sequential_refit
from src.utils.structure import get_specs, mask_from_kept


def _tv18(equal_g=False):
    torch.manual_seed(0)
    m = build_model("tv_resnet18", num_classes=1000, pretrained=False).double().eval()
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.2, 0.2)
            mod.running_var.uniform_(0.5, 1.5)
            mod.weight.data.uniform_(0.5, 1.5)
            mod.bias.data.uniform_(-0.1, 0.1)
            if equal_g:  # every channel of every BN has the same gain g = 0.8
                mod.weight.data = 0.8 * torch.sqrt(mod.running_var + mod.eps)
    return m


def _prune(specs, seed=0):
    sizes = [sp["producer"].weight.shape[0] for sp in specs]
    rng = np.random.default_rng(seed)
    kept = {l: (list(range(n)) if specs[l]["coupled"] else sorted(rng.choice(n, n // 2, replace=False).tolist()))
            for l, n in enumerate(sizes)}
    return sizes, kept


def _out(s, mask, x):
    with torch.no_grad():
        return s.forward_with_mask(x, mask)


def test_g2_equals_div_when_gains_equal():
    t = _tv18(equal_g=True)
    sizes, kept = _prune(get_specs(t))
    mask = mask_from_kept(kept, sizes)
    x = torch.randn(32, 3, 48, 48, dtype=torch.float64)
    xe = torch.randn(16, 3, 48, 48, dtype=torch.float64)
    outs = {}
    for sw in ("div", "g2"):
        s = copy.deepcopy(t)
        sequential_refit(s, t, mask, x, kept, scope="all", target="stream", ridge=1e-3, batch=16, stream_weight=sw)
        outs[sw] = _out(s, mask, xe)
    assert (outs["g2"] - outs["div"]).norm() / outs["div"].norm() < 1e-6


def test_g2_unpruned_is_exact():
    t = _tv18()
    specs = get_specs(t)
    sizes = [sp["producer"].weight.shape[0] for sp in specs]
    kept = {l: list(range(n)) for l, n in enumerate(sizes)}
    kept[1] = list(range(sizes[1] - 1))
    with torch.no_grad():
        specs[2]["producer"].weight[:, -1] = 0.0
    mask = mask_from_kept(kept, sizes)
    x = torch.randn(40, 3, 48, 48, dtype=torch.float64)
    s = copy.deepcopy(t)
    sequential_refit(s, t, mask, x, kept, scope="all", target="stream", ridge=1e-10, batch=16, stream_weight="g2")
    ys, yt = _out(s, mask, x), t(x)
    assert (ys - yt).norm() / yt.norm() < 1e-4


def test_g2_finite_for_vanishing_gain():
    """Residual-stream BN channels with gamma -> 0: 'div' divides the drift by ~1e-9 (huge pre-BN weights), 'g2'
    stays finite (those channels' weights -> 0) and still reduces the output error."""
    t = _tv18()
    blk = t.net.layer2[1]
    with torch.no_grad():
        blk.bn2.weight[:8] = 1e-9
        blk.bn2.weight[8:12] = 0.0
    specs = get_specs(t)
    sizes, kept = _prune(specs)
    mask = mask_from_kept(kept, sizes)
    x = torch.randn(32, 3, 48, 48, dtype=torch.float64)
    xe = torch.randn(16, 3, 48, 48, dtype=torch.float64)
    e0 = float((_out(copy.deepcopy(t), mask, xe) - t(xe)).pow(2).mean())
    w = {}
    for sw in ("div", "g2"):
        s = copy.deepcopy(t)
        rep = sequential_refit(s, t, mask, x, kept, scope="all", target="stream", ridge=1e-3, batch=16,
                               stream_weight=sw)
        conv = s.net.layer2[1].conv2
        assert _block_of(s, conv) is not None
        w[sw] = conv.weight.detach()
        assert all(np.isfinite(v) for v in rep.values())
        o = _out(s, mask, xe)
        assert torch.isfinite(o).all()
        if sw == "g2":
            assert float((o - t(xe)).pow(2).mean()) < e0
            assert w[sw][:12].abs().max() < 1e-3 * w[sw][12:].abs().max()
            assert torch.isfinite(s.net.layer2[1].bn2.bias).all()
    assert w["div"][:8].abs().max() > 1e3 * w["g2"][12:].abs().max()  # the blow-up g2 avoids


def test_g2_rejects_unknown_weight_and_names():
    t = _tv18()
    sizes, kept = _prune(get_specs(t))
    try:
        sequential_refit(copy.deepcopy(t), t, mask_from_kept(kept, sizes), torch.randn(4, 3, 32, 32, dtype=torch.float64),
                         kept, stream_weight="bogus")
        raise AssertionError("no error")
    except ValueError:
        pass
    seq = ["all", "stream", 1e-3, 2048, "none", "refit", 1.0, "g2", None]
    assert seq_config_name("Causal + LSQ + budget (s=1)", seq) == "abl:seq[sw=g2] Causal + LSQ + budget (s=1)"
    assert seq_config_name("X", ["all", "stream", 1e-3, 2048, "none", "keep", 1.0, "div", 0.1]) == \
        "abl:seq[head=keep,hridge=0.1] X"
    assert seq_config_name("X", ["all", "stream", 1e-3, 2048, "none"]) == "X + seq"
