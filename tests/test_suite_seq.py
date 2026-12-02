"""Sequential refit through the suite's baselines (every selector, incl. FLOPs-budget DeepAbstract) and the
aggregator's naming of seq rows."""
import importlib.util
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_seq_config_name():
    agg = _load("agg", "experiments/aggregate_results.py")
    ours = "Causal + LSQ + budget (s=1)"
    assert agg.seq_config_name(ours, None) == ours
    assert agg.seq_config_name(ours, ["all", "stream", 1e-3, 2048, "none"]) == ours + " + seq"
    assert agg.seq_config_name(ours, ["all", "stream", 1e-4, 2048, "none"]) == f"abl:seq[ridge=0.0001] {ours}"
    assert agg.seq_config_name("abl:ridge=0.01", ["all", "local", 1e-3, 512, "none"]) == \
        "abl:seq[target=local,samples=512] ridge=0.01"


def test_baselines_seq_every_selector(tmp_path):
    suite = _load("suite", "experiments/experiment_restructuring_suite.py")
    out = tmp_path / "seqbl"
    args = ["--model", "resnet56", "--dataset", "cifar10", "--seed", "0", "--suite", "baselines",
            "--budget_metric", "flops", "--smoke", "--synthetic_data", "--random_teacher", "--no_report",
            "--targets", "50", "--budgets", "uniform", "--repairs", "lsq",
            "--methods", "id", "random", "deepabstract",
            "--seq_refit", "all", "--seq_target", "stream", "--seq_bn", "none", "--out_dir", str(out)]
    state = suite.main(args) or json.load(open(out / "suite.json"))
    rows = {r["config"]: r for r in state["results"]}
    assert set(rows) == {"ID (QR) + LSQ (uniform)", "Random + LSQ (uniform)", "DeepAbstract + LSQ (uniform)"}
    for r in rows.values():
        assert r["seq_refit"] == ["all", "stream", 1e-3, 64, "none"]   # smoke: 64 refit images
        # random-teacher ResNet-56 logits are O(1e4), so slice_err (max abs logit diff) is only checked for finiteness
        assert r["repair"] == "lsq" and r["sliced"] and r["slice_err"] == r["slice_err"]
        assert abs(r["flops_pct"] - 50.0) <= 0.6
    agg = _load("agg", "experiments/aggregate_results.py")
    st = agg.load_states([str(tmp_path)], include_smoke=True)
    # smoke mode refits on 64 images, so the aggregator marks it as a seq ablation (never merged with paper rows)
    assert {r["config"] for r in st[0]["results"]} == {f"abl:seq[samples=64] {c}" for c in rows}


def test_deepabstract_units_mode_unchanged_in_baselines_methods():
    """--methods deepabstract in units mode must not reach run_generic (the standalone DA rows cover it)."""
    suite = _load("suite", "experiments/experiment_restructuring_suite.py")
    assert "deepabstract" not in suite.BASELINE_METHODS and suite.DA_FLOPS_METHOD == "deepabstract"
    assert [c["id"] for c in suite.MAIN_FLOPS][0] == "ours"
