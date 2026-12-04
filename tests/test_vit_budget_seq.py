"""Budget fix on transformers, refit knobs and aggregator naming of budget-fix rows (explore_results/VIT_BUDGET_SEQ.md)."""
import copy
import importlib.util
import json
import os

import numpy as np
import pytest
import torch

from src.utils import CausalRestructuringMethod as CR
from src.utils import budget as BUD
from src.utils import vit_prune as VP
from src.utils.structure import CostModel, mask_from_kept
from tests.test_vit import cmap_of, data, kept_plan, loader, tiny

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRID = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def _agg():
    spec = importlib.util.spec_from_file_location("agg", os.path.join(ROOT, "experiments", "aggregate_results.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _starving_profiles(layers):
    """One block looks almost free to prune (the isolated-layer profile), the others are expensive."""
    sens = {}
    for i, l in enumerate(layers):
        a = 1e-4 if i == 0 else 0.05 * (i + 1)
        sens[l] = {r: a * (1 - r) ** 2 for r in GRID}
        sens[l][1.0] = 0.0
    return sens


def test_mlp_counts_honour_floor_and_min_keep():
    m = tiny(dtype=torch.float32)
    cm = CostModel(m, (3, 32, 32))
    layers = [0, 2, 4]
    sens = _starving_profiles(layers)
    base = VP.mlp_counts(cm, layers, 40.0, "sens", sens)
    assert base == VP.mlp_counts(cm, layers, 40.0, "sens", sens, floor=None, min_keep=0.0)  # default unchanged
    assert min(base[l] / cm.sizes[l] for l in layers) < 0.3  # the cheap block is starved
    fixed = VP.mlp_counts(cm, layers, 40.0, "sens", sens, floor="auto", min_keep=0.3)
    assert sum(fixed.values()) == sum(base.values())  # same mlp ratio
    assert min(fixed[l] / cm.sizes[l] for l in layers) >= 0.3 - 1.0 / 48
    dp = VP.mlp_counts(cm, layers, 40.0, "sens", sens, "dp", floor="auto", min_keep=0.3)
    assert min(dp[l] / cm.sizes[l] for l in layers) >= 0.3 - 1.0 / 48


def test_suite_passes_budget_fix_to_mlp_counts():
    src = open(os.path.join(ROOT, "experiments", "experiment_restructuring_suite.py")).read()
    i = src.index("from src.utils.vit_prune import mlp_counts")
    assert "min_keep=args.budget_min_keep" in src[i:i + 400]


def test_lsq_row_weights():
    rng = np.random.default_rng(0)
    X = torch.tensor(rng.normal(size=(200, 5)))
    Y = torch.tensor(rng.normal(size=(200, 3)))
    w = torch.tensor(rng.integers(1, 4, size=200)).double()
    lin1, lin2 = torch.nn.Linear(5, 3).double(), torch.nn.Linear(5, 3).double()
    f = VP._LSQ()
    f.add(X, Y, w)
    f.solve_into(lin1, 0.0)
    rep = torch.repeat_interleave(torch.arange(200), w.long())  # integer weights == repeated rows
    g = VP._LSQ()
    g.add(X[rep], Y[rep])
    g.solve_into(lin2, 0.0)
    assert torch.allclose(lin1.weight, lin2.weight, atol=1e-8) and torch.allclose(lin1.bias, lin2.bias, atol=1e-8)


def test_refit_knobs_defaults_and_effect():
    m = tiny()
    x = data(256)
    sizes = m.layer_sizes()
    kept = kept_plan(m, 0.5)
    mask = mask_from_kept(kept, sizes).double()
    stats = CR.collect_activation_stats(m, loader(x), torch.device("cpu"), max_samples=256)
    lsq = CR.build_restructured_model(m, cmap_of(kept, sizes), "lsq", stats, torch.device("cpu"), ridge=1e-6)
    s0, s1 = copy.deepcopy(lsq), copy.deepcopy(lsq)
    VP.vit_sequential_refit(s0, m, mask, x, kept, scope="all", batch=100)
    VP.vit_sequential_refit(s1, m, mask, x, kept, scope="all", batch=100, cls_weight=1.0, token_stride=1,
                            head_ridge=None)
    for a, b in zip(s0.parameters(), s1.parameters()):
        assert torch.equal(a, b)
    s2 = copy.deepcopy(lsq)
    rep = VP.vit_sequential_refit(s2, m, mask, x, kept, scope="all", batch=100, cls_weight=17.0, token_stride=2,
                                  classifier=False)
    assert "head" not in rep and torch.equal(s2.classifier.weight, lsq.classifier.weight)
    assert not torch.equal(s2.blocks[1].fc2.weight, s0.blocks[1].fc2.weight)


def _suite(d, cfg_extra, rows):
    d.mkdir(parents=True)
    json.dump({"model": "tv_resnet50", "dataset": "imagenet", "seed": 0, "suite": "main", "budget_metric": "flops",
               "teacher_acc": 76.0, "config": dict({"smoke": False, "allocator": "greedy"}, **cfg_extra),
               "results": rows}, open(d / "suite.json", "w"))


@pytest.mark.parametrize("from_config", [True, False])
def test_aggregate_separates_budget_fix_rows(tmp_path, from_config):
    agg = _agg()
    ours = "Causal + LSQ + budget (s=1)"

    def rows(acc, uniform=True):
        r = [{"config": ours, "target": 44.0, "zs_acc": acc, "zs_agr": 80.0, "budget": "sens"}]
        if uniform:
            r.append({"config": "Causal + LSQ", "target": 44.0, "zs_acc": 55.0, "zs_agr": 70.0, "budget": "uniform"})
        return r
    base = tmp_path / "tv_resnet50_imagenet_seed0"
    _suite(base / "main_flops", {}, rows(48.5))
    seq = [dict(r, seq_refit=["all", "stream", 0.001, 2048, "none"]) for r in rows(50.7)]
    _suite(base / "main_flops_seq", {"seq_refit": ["all", "stream", 0.001, 2048, "none"]}, seq)
    fixes = {"fixA": (["auto", 0.3], "greedy", 64.6), "fixB": (["auto", 0.0], "greedy", 64.2),
             "fixC": (["auto", 0.3], "dp", 64.8)}
    for name, (bf, alloc, acc) in fixes.items():
        extra = {"budget_fix": bf, "allocator": alloc} if from_config else {}
        _suite(base / f"main_flops_{name}", extra, rows(acc, uniform=False))
        seq = [dict(r, seq_refit=["all", "stream", 0.001, 2048, "none"]) for r in rows(acc - 0.1, uniform=False)]
        _suite(base / f"main_flops_seq_{name}", dict(extra, seq_refit=["all", "stream", 0.001, 2048, "none"]), seq)
    out = tmp_path / "agg"
    agg.main(["--roots", str(tmp_path), "--out", str(out), "--no_plots"])
    C = json.load(open(out / "summary.json"))["groups"]["tv_resnet50|imagenet|flops"]["configs"]
    acc = lambda c: C[c]["44.0"]["zs_acc"][0]
    assert acc(ours) == 48.5 and acc(ours + " + seq") == 50.7
    assert acc(ours + " [floor+min0.3]") == 64.6
    assert acc(ours + " [floor]") == 64.2
    assert acc(ours + " [floor+min0.3, DP]") == 64.8
    assert acc(ours + " + seq [floor+min0.3]") == pytest.approx(64.5)
    assert acc("Causal + LSQ") == 55.0
    assert agg.budget_fix_tag(("auto", 0.3, "greedy")) == " [floor+min0.3]"


def test_vitfix_plan_parses_and_names_stay_distinct():
    import shlex
    import sys
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    import experiment_restructuring_suite as E
    lines = open(os.path.join(ROOT, "hpc", "plans", "vitfix.txt")).read().split("\n")
    lines = [ln for ln in lines if ln]
    assert len(lines) == 96 and len({ln.split("--out_dir ")[1].split()[0] for ln in lines}) == 96
    p = E.build_parser()
    for ln in lines:
        a = p.parse_args(shlex.split(ln)[1:])
        assert a.budget_floor == "auto" and a.suite == "vit" and a.sens_from
    agg = _agg()
    # the refit variants never merge with the vitseq rows (or with each other)
    names = {agg.seq_config_name("X", s) for s in (["all", "stream", 0.001, 2048, "none"],
                                                   ["all", "stream", 0.001, 8192, "none"],
                                                   ["all", "stream", 0.001, 8192, "none", "keep", 1.0])}
    assert names == {"X + seq", "abl:seq[samples=8192] X", "abl:seq[samples=8192,head=keep] X"}
