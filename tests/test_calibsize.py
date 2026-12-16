"""Calibration-size sweep (--calib_total N, --calib_seed; explore_results/CALIBSIZE_PLAN.md): nested subsets, cache /
profile keys and run_config that separate every N and permutation seed, and unchanged defaults."""
import importlib.util
import json
import os

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.utils import imagenet_data as ID

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SUITE = _load("suite_calibsize", "experiments/experiment_restructuring_suite.py")
from tests.test_imagenet_data import _make_shards  # noqa: E402


def _ids(n, offset=0):
    return TensorDataset(torch.arange(offset, offset + n).float().view(n, 1), torch.zeros(n, dtype=torch.long))


def _flat(loader):
    return [int(x) for b, _ in loader for x in b.view(-1)]


def test_flags_default_off_and_tag_empty():
    a = SUITE.build_parser().parse_args([])
    assert a.calib_total == 0 and a.calib_seed is None
    assert SUITE.calib_tag(a, False) == "" and SUITE.calib_tag(a, True) == ""
    b = SUITE.build_parser().parse_args(["--calib_total", "512", "--seed", "2"])
    assert SUITE.calib_tag(b, False) == "_ct512cs2" and SUITE.calib_tag(b, True) == "_ct512cs2ic4096"
    c = SUITE.build_parser().parse_args(["--calib_total", "512", "--seed", "2", "--calib_seed", "5"])
    assert SUITE.calib_tag(c, False) == "_ct512cs5"


def test_original_selection_is_not_nested():
    """Why the option exists: sorted rng.choice subsets of different sizes are not prefixes / supersets."""
    small = set(np.random.default_rng(0).choice(10000, size=256, replace=False).tolist())
    big = set(np.random.default_rng(0).choice(10000, size=512, replace=False).tolist())
    assert not small <= big


def test_nested_loaders_cifar_prefix_superset_and_seeded():
    tr, va = DataLoader(_ids(400), batch_size=32, shuffle=True), DataLoader(_ids(300, 1000), batch_size=32)
    t1, v1 = SUITE.nested_calib_loaders(tr, va, 64, 0, False)
    t2, v2 = SUITE.nested_calib_loaders(tr, va, 256, 0, False)
    a, b, c, d = _flat(t1), _flat(t2), _flat(v1), _flat(v2)
    assert len(a) == 64 and len(b) == 256 and b[:64] == a and d[:64] == c  # prefix => nested for every first-k
    assert all(x < 1000 for x in b) and all(x >= 1000 for x in d)  # pools stay separate
    assert _flat(t2) == b  # unshuffled: every pass gives the same order
    t3, _ = SUITE.nested_calib_loaders(tr, va, 64, 1, False)
    assert _flat(t3) != a  # other permutation seed, other subset
    with pytest.raises(ValueError):
        SUITE.nested_calib_loaders(tr, va, 301, 0, False)


def test_nested_loaders_imagenet_share_the_subset():
    calib = DataLoader(_ids(100), batch_size=16)
    t, v = SUITE.nested_calib_loaders(DataLoader(_ids(100), batch_size=16, shuffle=True), calib, 48, 0, True)
    assert _flat(t) == _flat(v) == list(range(48))
    with pytest.raises(ValueError):
        SUITE.nested_calib_loaders(calib, calib, 101, 0, True)


def test_wds_nested_selection_and_default_unchanged(tmp_path):
    """nested=True: the first calib_samples of one seeded permutation of the (cap-sized) pool, in permutation order;
    nested=False: exactly the original sorted rng.choice over the same pool."""
    root = str(tmp_path / "imagenet-1k")
    _make_shards(root, "train", 6, 10)
    _make_shards(root, "val", 1, 4)
    idx = str(tmp_path / "idx")
    key = lambda d: [(os.path.basename(r[0]), r[1]) for r in d.records]
    nst, _, info = ID.wds_datasets(root, None, calib_samples=12, seed=3, index_dir=idx, nested=True)
    dfl, _, info2 = ID.wds_datasets(root, None, calib_samples=12, seed=3, index_dir=idx)
    assert info == info2  # same pool (shards indexed in the same seeded order up to 4 x the request)
    shards = ID.find_shards(root, ID.DEFAULT_TRAIN_PATTERNS)
    pool = []
    for k in np.random.default_rng(3).permutation(len(shards))[:info["train_shards_indexed"]]:
        pool += [(os.path.basename(shards[k]), r[0]) for r in ID.ShardIndex(root, idx).get(shards[k])]
    assert key(dfl) == [pool[j] for j in np.sort(np.random.default_rng(3).choice(len(pool), 12, replace=False))]
    assert key(nst) == [pool[j] for j in np.random.default_rng(3).permutation(len(pool))[:12]]


def test_bnrecal_profile_loader_nested():
    tr, va = DataLoader(_ids(64), batch_size=16), DataLoader(_ids(64, 1000), batch_size=16)
    ld, n_rc, n_kl = SUITE.bnrecal_profile_loader(tr, va, 32, 48, "train", 512, 0, nested=True)
    x = _flat(ld)
    assert (n_rc, n_kl) == (48, 64) and x[:48] == list(range(48)) and x[48:] == list(range(1000, 1064))
    ld, n_rc, n_kl = SUITE.bnrecal_profile_loader(tr, DataLoader(_ids(2000, 1000), batch_size=16), 320, 32,
                                                  "train", 512, 0, nested=True)
    x = _flat(ld)
    assert (n_rc, n_kl) == (32, 512) and x[32:] == list(range(1320, 1832))  # the default KL slice val[320:832]


def _run(tmp_path, out, extra, cache="cache"):
    base = ["--model", "resnet56", "--dataset", "cifar10", "--seed", "0", "--suite", "main", "--budget_metric",
            "flops", "--smoke", "--synthetic_data", "--random_teacher", "--no_report", "--targets", "50",
            "--main_configs", "ours", "--profile_ref", "bnrecal", "--profile_recal_data", "train",
            "--profile_recal_images", "128", "--cache_dir", str(tmp_path / cache), "--out_dir", str(tmp_path / out)]
    SUITE.main(base + extra)
    return json.load(open(tmp_path / out / "suite.json"))


def test_suite_keys_separate_n_and_seed(tmp_path):
    """Cache files, profile keys and run_config differ for every N and permutation seed; the default run keeps
    exactly the f1319b0 keys (also checked bit-for-bit against f1319b0 in explore_results/CALIBSIZE_PLAN.md)."""
    d = _run(tmp_path, "d", [])
    a = _run(tmp_path, "a", ["--calib_total", "64"])
    b = _run(tmp_path, "b", ["--calib_total", "96"])
    c = _run(tmp_path, "c", ["--calib_total", "64", "--calib_seed", "1"])
    assert list(d["sensitivity"]) == ["lsq_s1.0_w0.5_kl_r0.001_bnfull_p16_c128_refbnrecal_rctrain128"]
    assert "calib_total" not in d["config"]
    assert list(a["sensitivity"]) == ["lsq_s1.0_w0.5_kl_r0.001_bnfull_p16_c64_refbnrecal_rctrain64_ct64cs0"]
    assert list(b["sensitivity"]) == ["lsq_s1.0_w0.5_kl_r0.001_bnfull_p16_c96_refbnrecal_rctrain96_ct96cs0"]
    assert list(c["sensitivity"]) == ["lsq_s1.0_w0.5_kl_r0.001_bnfull_p16_c64_refbnrecal_rctrain64_ct64cs1"]
    assert a["config"]["calib_total"] == {"n": 64, "seed": 0, "imagenet_calib": None, "nested": True}
    assert a["config"]["calib_samples"] == 64 and b["config"]["calib_samples"] == 96
    files = sorted(os.listdir(tmp_path / "cache"))
    causal = [f for f in files if f.endswith("_causal_cache_fp32.pt")]
    assert causal == sorted(["resnet56_cifar10_seed0_random0_synthetic_p16_int_causal_cache_fp32.pt",
                             "resnet56_cifar10_seed0_random0_synthetic_ct64cs0_p16_int_causal_cache_fp32.pt",
                             "resnet56_cifar10_seed0_random0_synthetic_ct96cs0_p16_int_causal_cache_fp32.pt",
                             "resnet56_cifar10_seed0_random0_synthetic_ct64cs1_p16_int_causal_cache_fp32.pt"])
    # resume with another N is refused; --sens_from of another N / of a default run is ignored
    with pytest.raises(RuntimeError):
        _run(tmp_path, "a", ["--calib_total", "96"])
    e = _run(tmp_path, "e", ["--calib_total", "96", "--sens_from", str(tmp_path / "a" / "suite.json"),
                             str(tmp_path / "d" / "suite.json")])
    assert "sens_from" not in e and list(e["sensitivity"]) == list(b["sensitivity"])
    f = _run(tmp_path, "f", ["--calib_total", "64", "--seq_refit", "all", "--seq_samples", "2048",
                             "--sens_from", str(tmp_path / "a" / "suite.json")])
    assert f["sens_from"] and f["config"]["seq_refit"][3] == 64  # same N: profile reused; refit capped at N
    assert f["sensitivity"] == a["sensitivity"]


def test_calib_seed_needs_calib_total(tmp_path):
    with pytest.raises(ValueError):
        _run(tmp_path, "x", ["--calib_seed", "1"])


CAL = ["calibsize_vit", "calibsize_vit_seq", "calibsize_r50", "calibsize_r50_dep", "calibsize_cifar",
       "calibsize_cifar_dep"]
MP = _load("make_plans_cal", "hpc/make_plans.py")
CP = _load("check_plans_cal", "hpc/check_plans.py")


def test_calibsize_plans_generated_and_checked():
    import re
    P = MP.plans()
    assert [len(P[p]) for p in CAL] == [72, 72, 15, 30, 12, 24]
    for p in CAL:
        assert open(os.path.join(ROOT, "hpc", "plans", f"{p}.txt")).read() == "\n".join(P[p]) + "\n"
    outs, errors, warnings, srcs = CP.check(CAL, results="")
    assert errors == [] and warnings == [] and len(outs) == 225
    cfg = open(os.path.join(ROOT, "hpc", "config.sh")).read()
    deps = {m.group(1): m.group(2).split() for m in re.finditer(r'^DEPENDS_(\w+)="([^"]*)"', cfg, re.M)}
    for where, src in srcs:  # every --sens_from is produced by a phase the line's phase waits for
        assert outs[os.path.dirname(src)].split(":")[0] in deps[where.split(":")[0]], (where, src)
    for p in CAL:
        for v in ("TIME", "MEM", "CPUS"):
            assert re.search(rf"(^|; ){v}_{p}=", cfg, re.M), (v, p)
        part = "gpu1" if "cifar" in p else "h200"
        assert re.search(rf"PARTITION_{p}=\$\{{PARTITION_{p}:-{part}\}}", cfg), p
        if part == "h200":
            assert re.search(rf"STAGE_{p}=\$\{{STAGE_{p}-localscratch\}}", cfg), p
        for l in P[p]:
            n = int(re.search(r"--calib_total (\d+)", l).group(1))
            assert "/calibsize/" in l and l.count("--calib_total") == 1
            assert all(d.endswith(f"_n{n}") for d in re.findall(r"--out_dir (\S+)", l))
            assert all(f"_n{n}/" in sf for sf in re.findall(r"--sens_from (\S+)", l))
            if "--dataset imagenet" in l and "--suite vit" in l:
                assert "--imagenet_calib 8192 --calib_samples 8192" in l and "--targets 30 40 60" in l
                assert n <= 8192
    # nothing else changed: every pre-existing phase still regenerates byte-identically
    for p, lines in P.items():
        assert open(os.path.join(ROOT, "hpc", "plans", f"{p}.txt")).read() == "\n".join(lines) + "\n", p


def test_aggregator_tags_sweep_rows():
    AG = _load("agg_cal", "experiments/aggregate_results.py")
    assert AG.calib_total_tag({"config": {}}) == ""
    st = {"config": {"calib_total": {"n": 512, "seed": 0, "imagenet_calib": 8192, "nested": True}}}
    assert AG.calib_total_tag(st) == " [calib:512]" and AG.is_fix_variant("x [calib:512]")


def _fake_suite(path, model, ds, metric, seed, n, rows, seq=False, teacher=80.0):
    cfg = {"calib_total": {"n": n, "seed": seed, "imagenet_calib": 8192, "nested": True}, "smoke": False}
    if seq:
        cfg["seq_refit"] = ["all", "stream", 0.001, min(n, 2048), "none"]
    os.makedirs(path, exist_ok=True)
    json.dump({"model": model, "dataset": ds, "budget_metric": metric, "seed": seed, "teacher_acc": teacher,
               "config": cfg, "results": [{"config": c, "target": t, "zs_acc": a} for c, t, a in rows]},
              open(os.path.join(path, "suite.json"), "w"))


def test_plot_calibsize_synthetic(tmp_path):
    PL = _load("plot_calibsize", "experiments/plot_calibsize.py")
    root = tmp_path / "results"
    for s in range(3):
        for n in (256, 1024, 8192):
            base = root / f"deit_s_imagenet_seed{s}" / "calibsize"
            acc = lambda t, off: 70 - t / 2 + np.log2(n) + off + s
            _fake_suite(str(base / f"vit_mlp_pbn_min03_n{n}"), "deit_s", "imagenet", "mlp", s, n,
                        [(PL.OURS, t, acc(t, 0)) for t in (30, 40, 60)] +
                        [("DVBP + OB2C (denoised var + LSQ, global)", t, acc(t, -1)) for t in (30, 40, 60)] +
                        [("Uniform + LSQ", 30, 1.0)])
            _fake_suite(str(base / f"vit_mlp_seq_pbn_min03_n{n}"), "deit_s", "imagenet", "mlp", s, n,
                        [(PL.OURS, t, acc(t, 1)) for t in (30, 40, 60)], seq=True)
    _fake_suite(str(root / "deit_s_imagenet_seed0" / "vit_mlp"), "deit_s", "imagenet", "mlp", 0, 0, [])  # no calib
    S, made = PL.main(["--roots", str(root), "--out", str(tmp_path / "out")])
    assert len(made) == 2 and all(os.path.getsize(f) > 0 for f in made)
    c = S["deit_s|imagenet|mlp"]["methods"]
    assert set(c) == {"ours", "ours + refit", "DVBP"} and set(c["ours"]) == {"30", "40", "60"}
    cell = c["ours"]["40"]["1024"]
    assert cell["seeds"] == [0, 1, 2] and abs(cell["mean"] - (70 - 20 + 10 + 1)) < 1e-9 and abs(cell["std"] - 1.0) < 1e-9
    assert S["deit_s|imagenet|mlp"]["teacher"] == 80.0
