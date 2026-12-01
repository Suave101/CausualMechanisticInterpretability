import importlib.util
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _agg():
    spec = importlib.util.spec_from_file_location("agg", os.path.join(ROOT, "experiments", "aggregate_results.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_holm():
    adj = _agg().holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])


def test_aggregate_end_to_end(tmp_path):
    agg = _agg()
    rng = np.random.default_rng(0)
    for seed in range(3):
        rows = []
        for t in (30.0, 50.0, 70.0):
            for cfg, base in (("Causal + LSQ + budget (s=1)", 90), ("L1-norm + LSQ (budget)", 80), ("L1-norm + mask (budget)", 40)):
                rows.append({"config": cfg, "target": t, "zs_acc": base - t / 10 + rng.normal(), "zs_agr": 90.0,
                             "flops_pct": 100 - t, "params_pct": 100 - t, "pct_kept": 80.0, "sliced": True,
                             "method": "x", "timings": {"eval": 1.0}})
        d = tmp_path / f"resnet56_cifar10_seed{seed}" / "baselines_flops"
        d.mkdir(parents=True)
        json.dump({"model": "resnet56", "dataset": "cifar10", "seed": seed, "suite": "baselines", "budget_metric": "flops",
                   "teacher_acc": 93.0, "config": {"smoke": False}, "results": rows, "timings": {"scores_causal_p256": 5.0}},
                  open(d / "suite.json", "w"))
    out = tmp_path / "agg"
    agg.main(["--roots", str(tmp_path), "--out", str(out)])
    s = json.load(open(out / "summary.json"))
    G = s["groups"]["resnet56|cifar10|flops"]
    assert G["configs"]["L1-norm + LSQ (budget)"]["50.0"]["zs_acc"][2] == 3
    t = G["tests"]["L1-norm + LSQ (budget)"]
    assert t["n_pairs"] == 9 and t["mean_diff"] > 5 and t["wilcoxon_p_holm"] < 0.05
    for f in ("tables.md", "tables.tex", "acc_vs_flops_resnet56_cifar10.png", "selection_resnet56_cifar10_flops.png"):
        assert (out / f).exists(), f
