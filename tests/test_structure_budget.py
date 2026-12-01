import numpy as np
import pytest
import torch

from src.models.registry import build_model
from src.utils import budget as BUD
from src.utils.structure import (CostModel, count_macs_params, get_specs, mask_from_kept, reduce_mask, slice_model)
from src.utils import CausalRestructuringMethod as CR

SHAPES = {"vgg16": (3, 32, 32), "resnet56": (3, 32, 32), "resnet18": (3, 32, 32), "resnet50": (3, 32, 32),
          "mlp3": (64,), "mlp5": (64,), "tv_resnet18": (3, 64, 64), "tv_resnet50": (3, 64, 64)}


def _model(name):
    torch.manual_seed(0)
    m = build_model(name, num_classes=10 if not name.startswith("tv_") else 1000)
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.uniform_(-0.1, 0.1)
            mod.running_var.uniform_(0.5, 1.5)
            mod.weight.data.uniform_(0.5, 1.5)
    return m.eval()


def _random_kept(sizes, frac, seed=0, coupled=()):
    rng = np.random.default_rng(seed)
    return {l: sorted(rng.choice(n, max(1, int(frac * n)), replace=False).tolist()) for l, n in enumerate(sizes)}


@pytest.mark.parametrize("name", list(SHAPES))
def test_sliced_equals_masked(name):
    m = _model(name)
    shape = SHAPES[name]
    sizes = [s["producer"].weight.shape[0] for s in get_specs(m)]
    kept = _random_kept(sizes, 0.4)
    mask = mask_from_kept(kept, sizes)
    sub, sl = slice_model(m, kept)
    assert sl == [l for l, s in enumerate(get_specs(m)) if not s["coupled"]]
    rmask = reduce_mask(mask, sizes, sl, kept)
    x = torch.randn(2, *shape)
    with torch.no_grad():
        a = m.forward_with_mask(x, mask)
        b = sub.forward_with_mask(x, rmask)
    assert torch.allclose(a, b, atol=1e-4, rtol=1e-4), (a - b).abs().max()
    # analytic cost of the plan == measured cost of the sliced modules
    cm = CostModel(m, shape)
    keeps = [len(kept[l]) for l in range(len(sizes))]
    assert cm.cost(keeps) == count_macs_params(sub, shape)
    assert cm.cost(sizes) == count_macs_params(m, shape)
    assert cm.cost(keeps, masked=True)["macs"] <= cm.cost(keeps)["macs"]


def test_lsq_then_slice_matches_masked():
    m = _model("vgg16")
    loader = [(torch.randn(16, 3, 32, 32), torch.zeros(16, dtype=torch.long)) for _ in range(4)]
    stats = CR.collect_activation_stats(m, loader, torch.device("cpu"), max_samples=64)
    sizes = [s["producer"].weight.shape[0] for s in get_specs(m)]
    kept = _random_kept(sizes, 0.5, seed=1)
    sub = CR.build_restructured_model(m, {l: [(u, [u]) for u in kept[l]] for l in kept}, "lsq", stats, torch.device("cpu"))
    mask = mask_from_kept(kept, sizes)
    sl_model, sl = slice_model(sub, kept)
    x = torch.randn(3, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(sub.forward_with_mask(x, mask), sl_model.forward_with_mask(x, reduce_mask(mask, sizes, sl, kept)),
                              atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("name", ["vgg16", "resnet56", "mlp3", "resnet18"])
@pytest.mark.parametrize("target", [30.0, 50.0, 70.0])
def test_flops_budgets_hit_target(name, target):
    m = _model(name)
    cm = CostModel(m, SHAPES[name])
    goal = BUD.target_macs(cm, target)
    rng = np.random.default_rng(0)
    layers = BUD.prunable_layers(cm, "flops")
    sens = {l: {r: float(rng.random() * (1 - r) ** 2) for r in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)} for l in layers}
    for counts in (BUD.uniform_counts(cm, "flops", target), BUD.greedy_counts(cm, "flops", target, sens),
                   BUD.dp_counts(cm, "flops", target, sens)):
        assert set(counts) == set(layers)
        macs = BUD.macs_of(cm, counts)
        assert abs(macs - goal) <= 0.01 * cm.full["macs"], (name, target, macs / cm.full["macs"])
        assert all(1 <= counts[l] <= cm.sizes[l] for l in layers)


def test_dp_prefers_insensitive_layers():
    m = _model("mlp3")
    cm = CostModel(m, (64,))
    grid = (0.1, 0.3, 0.5, 0.7, 1.0)
    sens = {0: {r: 10 * (1 - r) for r in grid}, 1: {r: 0.01 * (1 - r) for r in grid}, 2: {r: 10 * (1 - r) for r in grid}}
    for fn in (BUD.dp_counts, BUD.greedy_counts):
        c = fn(cm, "flops", 30.0, sens)
        assert c[1] < cm.sizes[1] and c[1] / cm.sizes[1] <= min(c[0] / cm.sizes[0], c[2] / cm.sizes[2])


def test_units_budget_counts():
    m = _model("resnet56")
    cm = CostModel(m, (3, 32, 32))
    c = BUD.uniform_counts(cm, "units", 30.0)
    assert len(c) == len(cm.sizes) and c[0] == round(0.3 * 16)
