import copy

import numpy as np
import torch

from src.models.registry import build_model
from src.utils.seqlsq import sequential_refit, _patches
from src.utils.structure import get_specs, mask_from_kept


def _model(name):
    torch.manual_seed(0)
    m = build_model(name, num_classes=10).eval()
    # non-trivial BN statistics
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.2, 0.2)
            mod.running_var.uniform_(0.5, 1.5)
    return m


def test_patches_reproduce_conv():
    conv = torch.nn.Conv2d(4, 5, 3, stride=2, padding=1, bias=False)
    x = torch.randn(2, 4, 8, 8)
    y = conv(x)
    rows = _patches(conv, x) @ conv.weight.reshape(5, -1).T
    assert torch.allclose(rows, y.permute(0, 2, 3, 1).reshape(-1, 5), atol=1e-5)


def test_unpruned_refit_is_identity():
    """Nothing pruned in front of a module -> the exact teacher weights are the least-squares solution."""
    t = _model("resnet56")
    s = copy.deepcopy(t)
    sizes = [sp["producer"].weight.shape[0] for sp in get_specs(t)]
    kept = {l: list(range(n)) for l, n in enumerate(sizes)}
    kept[1] = list(range(sizes[1] - 1))  # prune one channel of the first block's conv1 ...
    s_specs = get_specs(s)
    # ... but give it a zero outgoing weight in the teacher so the pruned model is exactly the teacher
    with torch.no_grad():
        for m in (t, s):
            get_specs(m)[2]["producer"].weight[:, -1] = 0.0
    mask = mask_from_kept(kept, sizes)
    x = torch.randn(64, 3, 32, 32)
    sequential_refit(s, t, mask, x, kept, scope="all", ridge=1e-8)
    with torch.no_grad():
        ys, yt = s.forward_with_mask(x, mask), t(x)
        # random-init ResNet-56 logits are O(1e4): compare relative error
        assert (ys - yt).norm() / yt.norm() < 5e-3  # fp32 Gram accumulation over 54 refit layers
    assert s_specs[2]["producer"].weight[:, -1].abs().max() < 1e-4


def _err(s, t, mask, x):
    with torch.no_grad():
        return float((s.forward_with_mask(x, mask) - t(x)).pow(2).mean())


def test_sequential_refit_reduces_output_error():
    for name in ("resnet56", "vgg16"):
        t = _model(name)
        sizes = [sp["producer"].weight.shape[0] for sp in get_specs(t)]
        rng = np.random.default_rng(0)
        coupled = [sp["coupled"] for sp in get_specs(t)]
        kept = {l: (sorted(rng.choice(n, n // 2, replace=False).tolist()) if not coupled[l] else list(range(n)))
                for l, n in enumerate(sizes)}
        mask = mask_from_kept(kept, sizes)
        x = torch.randn(96, 3, 32, 32)
        base = copy.deepcopy(t)
        e0 = _err(base, t, mask, x)
        for scope, target in (("consumers", "local"), ("all", "local"), ("all", "stream")):
            s = copy.deepcopy(t)
            sequential_refit(s, t, mask, x, kept, scope=scope, target=target, ridge=1e-4)
            e = _err(s, t, mask, x)
            assert e < e0, (name, scope, target, e, e0)


def test_resnet18_head_and_stream_blocks():
    """ResNet-18 (layer1..4 BasicBlocks, .linear head): the head is refit and conv2 finds its block."""
    from src.utils.seqlsq import _block_of, _head
    t = _model("resnet18")
    specs = get_specs(t)
    assert _head(t) is t.linear
    conv2s = [sp["producer"] for sp in specs if sp["coupled"]][1:]
    assert all(_block_of(t, c) is not None for c in conv2s)
    sizes = [sp["producer"].weight.shape[0] for sp in specs]
    rng = np.random.default_rng(0)
    kept = {l: (sorted(rng.choice(n, n // 2, replace=False).tolist()) if not specs[l]["coupled"] else list(range(n)))
            for l, n in enumerate(sizes)}
    mask = mask_from_kept(kept, sizes)
    x = torch.randn(32, 3, 32, 32)
    e0 = _err(copy.deepcopy(t), t, mask, x)
    s = copy.deepcopy(t)
    w0 = s.linear.weight.clone()
    sequential_refit(s, t, mask, x, kept, scope="all", target="stream", ridge=1e-4)
    assert not torch.equal(w0, s.linear.weight)
    assert _err(s, t, mask, x) < e0
