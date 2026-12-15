"""Unified sensitivity profiler (--profile_ref bnrecal) and data-draw determinism (--fixed_data);
explore_results/REVIEW_FIX_PROFILER.md."""
import importlib.util
import json
import os

import numpy as np
import pytest
import torch

from src.models.registry import build_model
from src.utils import CausalRestructuringMethod as CR
from src.utils.CMI_Method import compute_causal_fingerprints_and_scores
from src.utils.DataLoader import get_synthetic_dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    torch.manual_seed(0)
    model = build_model("resnet56", num_classes=10, in_dim=3).eval()
    train, val, _, _, _, _ = get_synthetic_dataset("cifar10", batch_size=16, n_train=128, n_val=96, seed=0)
    fps, scores, umap = compute_causal_fingerprints_and_scores(
        model, val, torch.device("cpu"), max_profile_samples=16, cache_dir=str(tmp_path_factory.mktemp("c")),
        model_id="t", score_layers={1, 3})
    return model, train, val, np.asarray(fps), np.asarray(scores, dtype=np.float64), umap


def _profile(setup, loader, **kw):
    model, _, _, fps, scores, umap = setup
    kw = dict(dict(fold_mode="sqrt", num_samples=32, recal_batches=2, layers={1, 3},
                   keep_grid=(0.99999, 0.5, 0.1, 1.0)), **kw)
    return CR.profile_layer_sensitivity(model, fps, scores, umap, loader, torch.device("cpu"), reserve_share=1.0, **kw)


def test_bnrecal_removes_the_shared_jump(setup):
    """keep 0.99999 prunes nothing: the paper profile still reports the BN re-estimation offset there (the same in
    every layer), the unified profile reports 0 (it is its own reference)."""
    _, train, val, *_ = setup
    old = _profile(setup, train, data_seed=0)
    diag = {}
    new = _profile(setup, val, reference="bnrecal", data_seed=0, diag=diag)
    for l in (1, 3):
        assert old[l][0.99999] > 1e-3          # the jump at q=1 of the paper profiles
        assert abs(new[l][0.99999]) < 1e-5     # measured D_l(1) = 0 under identical re-estimation
        assert new[l][1.0] == 0.0
        assert new[l][0.1] > new[l][0.99999]
    assert old[1][0.99999] == pytest.approx(old[3][0.99999], rel=0.5)  # layer-independent offset
    assert diag["teacher_vs_ref_kl"] == pytest.approx(old[1][0.99999], rel=0.5)
    assert diag["recal_images"] == 32 and diag["kl_images"] == 32


def test_profile_independent_of_loader_history(setup):
    _, train, val, *_ = setup
    a = _profile(setup, train, data_seed=0)
    b_new = _profile(setup, val, reference="bnrecal", data_seed=0)
    for _ in range(3):  # advance the shuffle generator and the global RNG, as earlier profiles in a suite do
        for _x in train:
            pass
        torch.rand(7)
    assert _profile(setup, train, data_seed=0) == a
    assert _profile(setup, val, reference="bnrecal", data_seed=0) == b_new
    # paper behaviour (data_seed None): the draw depends on the history
    c = _profile(setup, train)
    for _x in train:
        pass
    assert _profile(setup, train) != c


def test_draw_batches_small_loader():
    _, val, _, _, _, _ = get_synthetic_dataset("cifar10", batch_size=16, n_val=40, seed=0)
    X, Y = CR.draw_batches(val, 32, seed=0, skip=16)
    assert X.shape[0] == 32 and Y.shape[0] == 32


def _suite(tmp_path, name, *extra):
    suite = _load("suite", "experiments/experiment_restructuring_suite.py")
    out = tmp_path / name
    suite.main(["--model", "resnet56", "--dataset", "cifar10", "--seed", "0", "--suite", "main", "--budget_metric",
                "flops", "--smoke", "--synthetic_data", "--random_teacher", "--no_report", "--targets", "50",
                "--out_dir", str(out), *extra])
    return json.load(open(out / "suite.json"))


def test_suite_fixed_data_same_numbers_in_any_config_order(tmp_path):
    """The reviewer's 0.7-point gap: the same config computed after other profiles (another suite / config order)
    drew different calibration batches. With --fixed_data (implied by --profile_ref bnrecal) it no longer does."""
    ours = "Causal + LSQ + budget (s=1)"
    for flag, sfx in ((["--fixed_data"], "_fixed"), (["--profile_ref", "bnrecal"], "_refbnrecal")):
        a = _suite(tmp_path, "a" + sfx, "--main_configs", "ours", *flag)
        b = _suite(tmp_path, "b" + sfx, "--main_configs", "s03", "ours", *flag)
        key = f"lsq_s1.0_w0.5_kl_r0.001_bnfull_p16_c128{sfx}"
        assert a["sensitivity"][key] == b["sensitivity"][key]
        ra = {r["config"]: r for r in a["results"]}[ours]
        rb = {r["config"]: r for r in b["results"]}[ours]
        assert (ra["zs_acc"], ra["zs_agr"], ra["flops_pct"]) == (rb["zs_acc"], rb["zs_agr"], rb["flops_pct"])
        assert a["config"]["fixed_data"] is True
    assert a["config"]["profile_ref"] == "bnrecal" and "profile_diag" in a
    # paper mode: configs run in a fixed order (ours s=1 before s03, whatever the CLI order), so the s=1 profile is
    # always drawn first and is the same in both suites. The s=0.3 profile is the one drawn from an advanced loader
    # when ours ran before it: alone it differs from the same profile computed after ours.
    a = _suite(tmp_path, "a_paper", "--main_configs", "s03")
    b = _suite(tmp_path, "b_paper", "--main_configs", "s03", "ours")
    key = "lsq_s0.3_w0.5_kl_r0.001_bnfull_p16_c128"
    assert "fixed_data" not in a["config"] and "profile_ref" not in a["config"]
    assert a["sensitivity"][key] != b["sensitivity"][key]


def test_aggregator_profile_tag(tmp_path):
    agg = _load("agg", "experiments/aggregate_results.py")
    ours = "Causal + LSQ + budget (s=1)"
    st = {"model": "m", "dataset": "cifar10", "seed": 0, "suite": "main", "budget_metric": "flops",
          "config": {"profile_ref": "bnrecal", "fixed_data": True, "budget_fix": ["none", 0.3]},
          "results": [{"config": ours, "target": 50.0, "budget": "sens", "zs_acc": 1.0, "zs_agr": 1.0,
                       "seq_refit": ["all", "stream", 1e-3, 2048, "none"]},
                      {"config": "Top-score + LSQ (uniform)", "target": 50.0, "budget": "uniform", "zs_acc": 1.0,
                       "zs_agr": 1.0}]}
    d = tmp_path / "r" / "main_flops_pbn"
    d.mkdir(parents=True)
    json.dump(st, open(d / "suite.json", "w"))
    rows = agg.load_states([str(tmp_path / "r")])[0]["results"]
    assert [r["config"] for r in rows] == [f"{ours} + seq [profile:bnrecal] [min0.3]", "Top-score + LSQ (uniform)"]
    assert agg.is_fix_variant(rows[0]["config"])
    assert agg.profile_ref_tag({"config": {}}) == ""
