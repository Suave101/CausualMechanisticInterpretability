"""--joint_kl_images (suite: joint pruned-model KL vs the teacher on calibration images, minkeep_sweep) and
experiments/latency_bench.py (batch latency). explore_results/CAMPAIGN_WINTER.md."""
import importlib.util
import json
import os

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.models.registry import build_model

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SUITE = _load("suite_jkl", "experiments/experiment_restructuring_suite.py")
LAT = _load("latency_bench", "experiments/latency_bench.py")


def _loader(n=40, bs=16):
    g = torch.Generator().manual_seed(0)
    return DataLoader(TensorDataset(torch.randn(n, 3, 32, 32, generator=g), torch.zeros(n, dtype=torch.long)),
                      batch_size=bs, shuffle=False)


def test_flag_default_off():
    a = SUITE.build_parser().parse_args([])
    assert a.joint_kl_images == 0


def test_joint_kl_zero_for_teacher_and_matches_direct():
    torch.manual_seed(0)
    t = build_model("resnet56", num_classes=10).eval()
    s = build_model("resnet56", num_classes=10).eval()
    ld = _loader()
    kl0, logits = SUITE.joint_kl(t, ld, 24, torch.device("cpu"), teacher_fn=t)
    assert abs(kl0) < 1e-6 and logits.shape == (24, 10)  # first 24 images only (crosses a batch boundary)
    kl, same = SUITE.joint_kl(s, ld, 24, torch.device("cpu"), teacher_logits=logits)
    assert same is logits  # cached teacher logits are reused
    x = torch.cat([b for b, _ in ld])[:24]
    with torch.no_grad():
        tl, sl = torch.log_softmax(t(x), 1), torch.log_softmax(s(x), 1)
    assert abs(kl - (tl.exp() * (tl - sl)).sum(1).mean().item()) < 1e-5 and kl > 0


def test_latency_bench_slices_and_times(tmp_path):
    torch.manual_seed(0)
    teacher = build_model("resnet56", num_classes=10).eval()
    from src.utils.structure import get_specs
    specs = get_specs(teacher)
    l = next(i for i, s in enumerate(specs) if not s["coupled"])
    n = specs[l]["producer"].weight.shape[0]
    kept = {"ours|50": {str(l): list(range(0, n, 2))}}
    sliced, fn = LAT.build_pruned(teacher, kept["ours|50"])
    assert specs[l]["producer"].weight.shape[0] == n  # teacher untouched
    assert sum(p.numel() for p in sliced.parameters()) < sum(p.numel() for p in teacher.parameters())
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert fn(x).shape == (2, 10)
    kp, out = tmp_path / "kept.json", tmp_path / "lat.json"
    kp.write_text(json.dumps(kept))
    res = LAT.main(["--model", "resnet56", "--dataset", "cifar10", "--kept", str(kp), "--batch_sizes", "2",
                    "--dtypes", "fp32", "--compile", "off", "--warmup", "1", "--iters", "2", "--out", str(out)])
    r = json.load(open(out))["rows"]
    assert set(r) == {"teacher", "ours|50"} and r["ours|50"]["fp32|compile_off|b2"]["speedup"] > 0
    assert res["rows"]["teacher"]["fp32|compile_off|b2"]["speedup"] == 1.0


def test_suite_smoke_joint_kl_and_diag_reuse(tmp_path):
    """End to end: kl_vs_teacher on every row with --joint_kl_images; the bnrecal teacher_vs_ref_kl diagnostics
    come along with a --sens_from profile (pbn_recal_variants seq lines)."""
    base = ["--model", "resnet56", "--dataset", "cifar10", "--seed", "0", "--suite", "main", "--budget_metric",
            "flops", "--smoke", "--synthetic_data", "--random_teacher", "--no_report", "--targets", "50",
            "--main_configs", "ours", "--profile_ref", "bnrecal"]
    a, b = tmp_path / "a", tmp_path / "b"
    sa = SUITE.main(base + ["--joint_kl_images", "32", "--out_dir", str(a)]) or json.load(open(a / "suite.json"))
    assert all(r["kl_vs_teacher"] >= 0 and r["kl_images"] == 32 for r in sa["results"])
    assert any("teacher_vs_ref_kl" in d for d in sa["profile_diag"].values())
    sb = SUITE.main(base + ["--out_dir", str(b), "--sens_from", str(a / "suite.json")]) or \
        json.load(open(b / "suite.json"))
    assert sb["profile_diag"] == sa["profile_diag"]
    assert all("kl_vs_teacher" not in r for r in sb["results"])  # default off
