"""Sensitivity-budget profile conditioning (floor subtraction, per-layer min keep); see explore_results/R50_BUDGET.md."""
import numpy as np
import pytest
import torch

from src.models.registry import build_model
from src.utils import budget as BUD
from src.utils.structure import CostModel

GRID = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _cost(name="tv_resnet50"):
    torch.manual_seed(0)
    m = build_model(name, num_classes=1000).eval()
    return CostModel(m, (3, 64, 64))


def _floored_profiles(cm, floor=0.02, seed=0):
    """ResNet-50-like profiles: a constant offset at every keep < 1 plus a small, slowly rising signal."""
    rng = np.random.default_rng(seed)
    layers = BUD.prunable_layers(cm, "flops")
    sens = {}
    for l in layers:
        a = rng.uniform(0.002, 0.02)
        sens[l] = {r: floor + a * (1 - r) ** 2 + rng.uniform(0, 1e-3) for r in GRID}
        sens[l][1.0] = 0.0
    return sens, layers


def test_condition_sensitivity():
    sens = {0: {0.1: 0.5, 0.5: 0.1, 0.9: 0.03, 1.0: 0.0}, 1: {0.1: 0.2, 0.5: 0.05, 0.9: 0.02, 1.0: 0.0}}
    assert BUD.sensitivity_floor(sens) == pytest.approx(0.02)
    c = BUD.condition_sensitivity(sens, "auto", 0.3)
    assert set(c[0]) == {0.5, 0.9, 1.0}
    assert c[0][0.9] == pytest.approx(0.01) and c[1][0.9] == 0.0 and c[0][1.0] == 0.0
    assert c[1][0.5] == pytest.approx(0.03)
    assert BUD.condition_sensitivity(sens, 0.05)[1][0.9] == 0.0  # clipped at 0
    assert sens[0][0.1] == 0.5  # input untouched


def test_defaults_unchanged():
    cm = _cost()
    sens, _ = _floored_profiles(cm)
    for fn in (BUD.greedy_counts, BUD.dp_counts):
        assert fn(cm, "flops", 50, sens) == fn(cm, "flops", 50, sens, floor=None, min_keep=0.0)


@pytest.mark.parametrize("target", [44, 63])
def test_floor_and_cap_stop_starvation(target):
    cm = _cost()
    sens, layers = _floored_profiles(cm)
    goal = BUD.target_macs(cm, target)
    plain = BUD.greedy_counts(cm, "flops", target, sens)
    fixed = BUD.greedy_counts(cm, "flops", target, sens, floor="auto", min_keep=0.3)
    ratio = lambda c: np.array([c[l] / cm.sizes[l] for l in layers])
    # the offset makes the plain greedy cut few layers deeply; the fix spreads the cut
    assert (ratio(fixed) >= 0.999).sum() < (ratio(plain) >= 0.999).sum()
    assert ratio(fixed).min() >= 0.3 - 1.0 / min(cm.sizes[l] for l in layers) - 1e-9
    for c in (plain, fixed, BUD.dp_counts(cm, "flops", target, sens, floor="auto", min_keep=0.3)):
        assert abs(BUD.macs_of(cm, c) - goal) <= 0.006 * cm.full["macs"]


def test_suite_flags_recorded(tmp_path):
    import importlib.util
    import json
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location("suite_bf", os.path.join(root, "experiments", "experiment_restructuring_suite.py"))
    suite = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(suite)
    out = tmp_path / "fix"
    args = ["--model", "resnet56", "--dataset", "cifar10", "--seed", "0", "--suite", "main", "--budget_metric", "flops",
            "--smoke", "--synthetic_data", "--random_teacher", "--no_report", "--targets", "50",
            "--main_configs", "ours", "--budget_floor", "auto", "--budget_min_keep", "0.3", "--out_dir", str(out)]
    state = suite.main(args) or json.load(open(out / "suite.json"))
    assert state["config"]["budget_fix"] == ["auto", 0.3]
    assert [r["config"] for r in state["results"]] == ["Causal + LSQ + budget (s=1)"]
    assert abs(state["results"][0]["flops_pct"] - 50.0) <= 1.0
    a = suite.build_parser().parse_args([])  # defaults = paper behaviour
    assert a.budget_floor == "none" and a.budget_min_keep == 0.0
