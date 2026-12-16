"""--profile_recal_data / --profile_recal_images: the BN re-estimation set of the unified profiler (--profile_ref
bnrecal) on augmented training images or more images, with the KL images unchanged. Defaults keep the existing
behaviour. explore_results/CAMPAIGN_WINTER.md (batch pbn_recal_variants)."""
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


SUITE = _load("suite_recal", "experiments/experiment_restructuring_suite.py")
BS, N_DEF, KL = 16, 32, 32  # 2 recal batches of 16 by default, 32 KL images


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    torch.manual_seed(0)
    model = build_model("resnet56", num_classes=10, in_dim=3).eval()
    train, val, _, _, _, _ = get_synthetic_dataset("cifar10", batch_size=BS, n_train=256, n_val=256, seed=0)
    fps, scores, umap = compute_causal_fingerprints_and_scores(
        model, val, torch.device("cpu"), max_profile_samples=16, cache_dir=str(tmp_path_factory.mktemp("c")),
        model_id="t", score_layers={1, 3})
    return model, train, val, np.asarray(fps), np.asarray(scores, dtype=np.float64), umap


def _profile(setup, loader, recal_batches, diag=None):
    model, _, _, fps, scores, umap = setup
    return CR.profile_layer_sensitivity(model, fps, scores, umap, loader, torch.device("cpu"), reserve_share=1.0,
                                        fold_mode="sqrt", num_samples=KL, recal_batches=recal_batches, layers={1, 3},
                                        keep_grid=(0.5, 0.1, 1.0), reference="bnrecal", data_seed=0, diag=diag)


def _all(loader):
    return torch.cat([x for x, _ in loader])


def test_default_count_eval_is_the_default_profile(setup):
    _, train, val, *_ = setup
    ld = SUITE.bnrecal_profile_loader(train, val, N_DEF, N_DEF, "eval", KL, seed=0)
    X, _ = CR.draw_batches(val, N_DEF + KL, seed=0)
    assert torch.equal(_all(ld), X)  # the same images in the same order
    assert _profile(setup, ld, N_DEF // BS) == _profile(setup, val, N_DEF // BS)


def test_more_eval_images_keep_the_kl_images(setup):
    _, train, val, *_ = setup
    V = _all(val)
    ld = SUITE.bnrecal_profile_loader(train, val, N_DEF, 96, "eval", KL, seed=0)
    X = _all(ld)
    assert X.shape[0] == 96 + KL
    assert torch.equal(X[:N_DEF], V[:N_DEF])                        # the default recal images first,
    assert torch.equal(X[N_DEF:96], V[N_DEF + KL:96 + KL])         # then new ones, disjoint from the KL set
    assert torch.equal(X[96:], V[N_DEF:N_DEF + KL])                # KL images = the default ones
    diag = {}
    prof = _profile(setup, ld, 96 // BS, diag)
    assert diag["recal_images"] == 96 and diag["kl_images"] == KL
    assert prof != _profile(setup, val, N_DEF // BS)


def test_train_images_seeded_and_kl_unchanged(setup):
    _, train, val, *_ = setup
    V = _all(val)
    a = SUITE.bnrecal_profile_loader(train, val, N_DEF, 48, "train", KL, seed=3)
    b = SUITE.bnrecal_profile_loader(train, val, N_DEF, 48, "train", KL, seed=3)
    c = SUITE.bnrecal_profile_loader(train, val, N_DEF, 48, "train", KL, seed=4)
    idx = np.random.default_rng(3).permutation(len(train.dataset))[:48]
    assert torch.equal(torch.stack([a.dataset.datasets[0][i][0] for i in range(48)]),
                       torch.stack([train.dataset[int(j)][0] for j in idx]))
    assert torch.equal(_all(a)[48:], V[N_DEF:N_DEF + KL])
    assert _profile(setup, a, 3) == _profile(setup, b, 3)            # deterministic
    assert not torch.equal(_all(a)[:48], _all(c)[:48])               # the seed picks the images


def test_too_few_validation_images(setup):
    _, train, val, *_ = setup
    with pytest.raises(ValueError):
        SUITE.bnrecal_profile_loader(train, val, N_DEF, 1024, "eval", KL, seed=0)


def _suite(tmp_path, name, *extra):
    out = tmp_path / name
    SUITE.main(["--model", "resnet56", "--dataset", "cifar10", "--seed", "0", "--suite", "main", "--budget_metric",
                "flops", "--smoke", "--synthetic_data", "--random_teacher", "--no_report", "--targets", "50",
                "--main_configs", "ours", "--out_dir", str(out), *extra])
    return json.load(open(out / "suite.json"))


def test_suite_flags(tmp_path):
    base = "lsq_s1.0_w0.5_kl_r0.001_bnfull_p16_c128_refbnrecal"
    d = _suite(tmp_path, "default", "--profile_ref", "bnrecal")
    assert "profile_recal" not in d["config"] and list(d["sensitivity"]) == [base]
    # smoke default: 2 batches of 32 = 64 recal images; stated explicitly it is the same profile under its own key
    e = _suite(tmp_path, "eval64", "--profile_ref", "bnrecal", "--profile_recal_images", "64")
    assert e["config"]["profile_recal"] == ["eval", 64]
    assert e["sensitivity"][base + "_rceval64"] == d["sensitivity"][base]
    t = _suite(tmp_path, "train", "--profile_ref", "bnrecal", "--profile_recal_data", "train",
               "--profile_recal_images", "90")  # rounded up to 3 batches of 32
    assert t["config"]["profile_recal"] == ["train", 96]
    key = base + "_rctrain96"
    assert list(t["sensitivity"]) == [key] and t["profile_diag"][key]["recal_images"] == 96
    with pytest.raises(ValueError):
        _suite(tmp_path, "bad", "--profile_recal_data", "train")  # needs --profile_ref bnrecal


def test_aggregator_tag():
    agg = _load("agg_recal", "experiments/aggregate_results.py")
    assert agg.profile_ref_tag({"config": {"profile_ref": "bnrecal"}}) == " [profile:bnrecal]"
    tag = agg.profile_ref_tag({"config": {"profile_ref": "bnrecal", "profile_recal": ["train", 320]}})
    assert tag == " [profile:bnrecal recal:train320]" and agg.is_fix_variant("x" + tag)
