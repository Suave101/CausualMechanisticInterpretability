"""experiments/latency_bench.py v2 (explore_results/LATENCY_V2.md): the forward pass that is timed computes what the
suite's forward_with_mask path computes, coupled-layer pruning falls back to an equal-overhead masked comparison,
multiple-of-8 padding, and the JSON stays backward compatible."""
import importlib.util
import json
import os

import torch

from src.models.registry import build_model
from src.utils.structure import get_specs, mask_from_kept

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("latency_bench_v2", os.path.join(ROOT, "experiments", "latency_bench.py"))
LAT = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(LAT)


def _tiny():
    torch.manual_seed(0)
    t = build_model("resnet56", num_classes=10).eval()
    specs = get_specs(t)
    free = [i for i, s in enumerate(specs) if not s["coupled"]]
    coupled = [i for i, s in enumerate(specs) if s["coupled"]]
    return t, specs, free, coupled


def _odd_kept(specs, layers):
    return {str(l): list(range(1, specs[l]["producer"].weight.shape[0], 3)) for l in layers}


def test_plain_sliced_forward_matches_masked_paths():
    t, specs, free, _ = _tiny()
    kept = _odd_kept(specs, free[:4])
    info = LAT.prepare_pruned(t, kept)
    assert info["all_ones"] and info["coupled_pruned"] == []
    fn, path = LAT.timing_fn(info, "auto")
    assert path == "plain" and fn is info["model"]
    x = torch.randn(3, 3, 32, 32)
    sizes = [s["producer"].weight.shape[0] for s in specs]
    full = {int(l): v for l, v in kept.items()}
    with torch.no_grad():
        y = fn(x)
        assert torch.allclose(y, info["model"].forward_with_mask(x, info["rmask"]), atol=1e-5)
        # and the unsliced teacher with the full-length mask (what the suite evaluates)
        assert torch.allclose(y, t.forward_with_mask(x, mask_from_kept(full, sizes)), atol=1e-4)
    _, f2 = LAT.build_pruned(t, kept)
    with torch.no_grad():
        assert torch.allclose(f2(x), y)


def test_coupled_pruning_uses_masked_path_for_both():
    t, specs, free, coupled = _tiny()
    kept = _odd_kept(specs, free[:2] + coupled[-1:])
    info = LAT.prepare_pruned(t, kept)
    assert not info["all_ones"] and info["coupled_pruned"] == coupled[-1:]
    fn, path = LAT.timing_fn(info, "auto")
    assert path == "masked"
    try:
        LAT.timing_fn(info, "plain")
        raise AssertionError("plain path must refuse a mask with zeros")
    except ValueError:
        pass
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        assert torch.allclose(fn(x), info["model"].forward_with_mask(x, info["rmask"]))
        n = sum(s["producer"].weight.shape[0] for s in specs)
        assert torch.allclose(t.forward_with_mask(x, torch.ones(n)), t(x), atol=1e-5)


def test_pad_to_multiple_of_8():
    t, specs, free, _ = _tiny()
    kept = _odd_kept(specs, free[:5])
    exact, padded = LAT.prepare_pruned(t, kept, pad=1), LAT.prepare_pruned(t, kept, pad=8)
    assert exact["not_mult8"] > 0 and padded["not_mult8"] == 0 and padded["all_ones"]
    for l in free[:5]:
        n = specs[l]["producer"].weight.shape[0]
        assert padded["widths"][l] % 8 == 0 or padded["widths"][l] == n
        assert exact["widths"][l] <= padded["widths"][l] < exact["widths"][l] + 8
    sizes = [s["producer"].weight.shape[0] for s in specs]
    full = {l: list(range(n)) for l, n in enumerate(sizes)}
    full.update({int(l): v for l, v in kept.items()})
    pk = LAT.pad_kept(full, sizes, [s["coupled"] for s in specs], 8)
    assert all(set(full[l]) <= set(pk[l]) for l in full)


def test_main_json_backward_compatible(tmp_path):
    t, specs, free, coupled = _tiny()
    kept = {"ours|50": _odd_kept(specs, free[:3]), "ours|70": _odd_kept(specs, free[:3] + coupled[-1:])}
    kp, out = tmp_path / "kept.json", tmp_path / "lat.json"
    kp.write_text(json.dumps(kept))
    LAT.main(["--model", "resnet56", "--dataset", "cifar10", "--kept", str(kp), "--batch_sizes", "2", "--dtypes",
              "fp32", "--compile", "off", "--warmup", "1", "--iters", "3", "--repeats", "2", "--pad", "1", "8",
              "--out", str(out)])
    d = json.load(open(out))
    r = d["rows"]
    assert set(r) == {"teacher", "teacher_masked", "ours|50", "ours|70", "ours|50 [pad8]", "ours|70 [pad8]"}
    k = "fp32|compile_off|b2"
    for name, row in r.items():
        s = row[k]
        assert {"ms", "img_s", "speedup", "ms_p10", "ms_p90", "speedup_p10", "speedup_p90"} <= set(s)
        assert s["ms_p10"] <= s["ms"] <= s["ms_p90"] and len(s["ms_rounds"]) == 2
    assert r["teacher"][k]["speedup"] == 1.0 and r["teacher_masked"][k]["speedup"] == 1.0
    assert r["ours|50"]["timing_path"] == "plain" and r["ours|50"]["teacher_row"] == "teacher"
    assert r["ours|70"]["timing_path"] == "masked" and r["ours|70"]["teacher_row"] == "teacher_masked"
    assert "params" in r["ours|50"] and d["timing"]["repeats"] == 2
    assert all(v["max_abs_diff_vs_masked"] < 1e-4 for v in d["row_info"].values())


def test_defaults_raised():
    import inspect
    src = inspect.getsource(LAT.main)
    assert '"--warmup", type=int, default=50' in src and '"--iters", type=int, default=200' in src
    assert '"--repeats", type=int, default=5' in src
