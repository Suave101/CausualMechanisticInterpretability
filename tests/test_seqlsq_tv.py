"""Sequential LSQ refit on the torchvision ImageNet ResNets (Bottleneck blocks of tv_resnet50, fc head).
Random weights, small synthetic inputs (64x64 keeps it CPU-fast; the network is fully convolutional + avgpool)."""
import copy

import numpy as np
import torch

from src.models.registry import build_model
from src.utils.seqlsq import _block_of, _head, sequential_refit
from src.utils.structure import get_specs, mask_from_kept


def _tv(name):
    torch.manual_seed(0)
    m = build_model(name, num_classes=1000, pretrained=False).double().eval()
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.2, 0.2)
            mod.running_var.uniform_(0.5, 1.5)
            mod.weight.data.uniform_(0.5, 1.5)  # torchvision zero-inits nothing here, but keep gammas away from 0
    return m


def _err(s, t, mask, x):
    with torch.no_grad():
        return float((s.forward_with_mask(x, mask) - t(x)).pow(2).mean())


def test_tv_resnet50_blocks_and_head():
    t = _tv("tv_resnet50")
    specs = get_specs(t)
    assert _head(t) is t.net.fc
    coupled = [sp["producer"] for sp in specs if sp["coupled"]]
    assert coupled[0] is t.net.conv1 and _block_of(t, coupled[0]) is None  # stem: no block
    blocks = [b for layer in (t.net.layer1, t.net.layer2, t.net.layer3, t.net.layer4) for b in layer]
    assert coupled[1:] == [b.conv3 for b in blocks]
    x = torch.randn(2, 256, 8, 8, dtype=torch.float64)
    for b in blocks:
        r = _block_of(t, b.conv3)
        assert r is not None and r.conv1 is b.conv1
        if b.downsample is None:
            assert r.shortcut(x) is x
    b = t.net.layer2[0]
    assert torch.equal(_block_of(t, b.conv3).shortcut(x), b.downsample(x))
    # block-internal convs are not residual producers
    assert _block_of(t, blocks[0].conv2) is None


def _prune_half(specs, seed=0, layers=None):
    sizes = [sp["producer"].weight.shape[0] for sp in specs]
    rng = np.random.default_rng(seed)
    kept = {}
    for l, n in enumerate(sizes):
        if specs[l]["coupled"] or (layers is not None and l not in layers):
            kept[l] = list(range(n))
        else:
            kept[l] = sorted(rng.choice(n, n // 2, replace=False).tolist())
    return sizes, kept


def test_tv_resnet50_unpruned_refit_is_exact():
    """One pruned channel with zero outgoing weight: the pruned model equals the teacher, so the exact refit
    (tiny ridge, float64) must reproduce it, through every Bottleneck (stream target with downsample) and fc."""
    t = _tv("tv_resnet50")
    specs_t = get_specs(t)
    sizes = [sp["producer"].weight.shape[0] for sp in specs_t]
    kept = {l: list(range(n)) for l, n in enumerate(sizes)}
    l0 = 1  # layer1[0].conv1
    kept[l0] = list(range(sizes[l0] - 1))
    with torch.no_grad():
        specs_t[l0 + 1]["producer"].weight[:, -1] = 0.0  # layer1[0].conv2 ignores that channel
    mask = mask_from_kept(kept, sizes)
    x = torch.randn(48, 3, 64, 64, dtype=torch.float64)
    for target in ("local", "stream"):
        s = copy.deepcopy(t)
        rep = sequential_refit(s, t, mask, x, kept, scope="all", target=target, ridge=1e-10, batch=16)
        assert len(rep) == len(specs_t) - l0 + 1  # every producer from the first pruned one + fc
        with torch.no_grad():
            ys, yt = s.forward_with_mask(x, mask), t(x)
        assert (ys - yt).norm() / yt.norm() < 1e-4, target
        assert get_specs(s)[l0 + 1]["producer"].weight[:, -1].abs().max() < 1e-6


def test_tv_resnet50_refit_reduces_error():
    t = _tv("tv_resnet50")
    specs = get_specs(t)
    # prune the internal convs of layer3/layer4 (keeps the CPU test small: fewer refit layers)
    first = next(i for i, sp in enumerate(specs) if sp["producer"] is t.net.layer3[0].conv1)
    sizes, kept = _prune_half(specs, layers=set(range(first, len(specs))))
    mask = mask_from_kept(kept, sizes)
    x = torch.randn(64, 3, 64, 64, dtype=torch.float64)
    xe = torch.randn(32, 3, 64, 64, dtype=torch.float64)
    e0 = _err(copy.deepcopy(t), t, mask, xe)
    errs = {}
    for scope, target in (("consumers", "local"), ("all", "local"), ("all", "stream")):
        s = copy.deepcopy(t)
        w0 = s.net.fc.weight.clone()
        sequential_refit(s, t, mask, x, kept, scope=scope, target=target, ridge=1e-3, batch=32)
        assert not torch.equal(w0, s.net.fc.weight)
        errs[(scope, target)] = _err(s, t, mask, xe)
        assert errs[(scope, target)] < e0, (scope, target, errs, e0)


def test_tv_resnet18_stream_blocks():
    t = _tv("tv_resnet18")
    specs = get_specs(t)
    coupled = [sp["producer"] for sp in specs if sp["coupled"]][1:]
    assert all(_block_of(t, c) is not None for c in coupled)
    sizes, kept = _prune_half(specs)
    mask = mask_from_kept(kept, sizes)
    x = torch.randn(48, 3, 64, 64, dtype=torch.float64)
    e0 = _err(copy.deepcopy(t), t, mask, x)
    s = copy.deepcopy(t)
    sequential_refit(s, t, mask, x, kept, scope="all", target="stream", ridge=1e-3, batch=16)
    assert _err(s, t, mask, x) < e0
