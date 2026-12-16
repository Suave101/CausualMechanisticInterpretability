"""Throughput of sliced (pruned) models against their teacher: batch sizes x fp32/fp16 x torch.compile off/on.

The pruned architectures come from the suite's --dump_kept JSON ({'<config>|<target>': {layer: [kept units]}}); only
the per-layer widths matter for speed, so the teacher is built with random weights (no checkpoint, no data).

Fair comparison (explore_results/LATENCY_V2.md). Coupled layers (residual stream) are never sliced; when a row prunes
units of a coupled layer, the reduced mask `rmask` of the sliced model is not all ones and those units can only be
zeroed by forward_with_mask. Per row, --timing_path auto (default) picks
  plain   rmask is all ones (the sliced model already removed every pruned unit): time sliced(x) against teacher(x);
  masked  rmask has zeros: time sliced.forward_with_mask(x, rmask) against teacher.forward_with_mask(x, ones), so
          both carry the same per-layer hook / mask overhead (the teacher's masked time is the row "teacher_masked").
--timing_path legacy reproduces the v1 benchmark (pruned rows through forward_with_mask, teacher plain).

--pad 1 8 also times every row with each sliced layer's kept count rounded up to a multiple of 8 (extra units are the
lowest-index pruned ones; fp16 tensor-core friendly widths). Padded rows ('<row> [pad8]') are for timing only: they
are not the evaluated pruned models and carry no accuracy claim.

Timing: per (compile, dtype, batch) every model is warmed up, then --repeats rounds each time --iters forward passes,
models interleaved within a round (reduces drift / thermal bias). Fields per setting: ms (median of the per-round
medians), img_s, speedup (teacher ms / ms, same path), plus ms_p10 / ms_p90 / ms_min / ms_max over the round
medians, iter_ms_p10 / iter_ms_p90 over all timed iterations, ms_rounds, and teacher_row. torch.compile uses
dynamic=False so every batch size gets its own static graph, and dynamo's recompile limit is raised so that no row
silently falls back to eager (v1 hit the default limit of 8 on the DeiT runs).

    python experiments/latency_bench.py --model tv_resnet50 --dataset imagenet \\
        --kept results/tv_resnet50_imagenet_seed0/main_flops_pbn_lat/kept.json --out results/latency/v2_h200_tv_resnet50.json

explore_results/CAMPAIGN_WINTER.md (batch latency, review item E8), explore_results/LATENCY_V2.md."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.registry import build_model  # noqa: E402
from src.utils.structure import get_specs, mask_from_kept, reduce_mask, slice_model  # noqa: E402

NUM_CLASSES = {"cifar10": 10, "cifar100": 100, "imagenet": 1000}
INPUT = {"cifar10": (3, 32, 32), "cifar100": (3, 32, 32), "imagenet": (3, 224, 224)}
PATHS = ("auto", "plain", "masked", "legacy")


def pad_kept(full, sizes, coupled, multiple):
    """Round the kept count of every sliceable (non-coupled, pruned) layer up to a multiple of `multiple` by adding
    the lowest-index pruned units (timing only). Coupled layers are left as they are (never sliced)."""
    if multiple <= 1:
        return full
    out = {}
    for l, n in enumerate(sizes):
        k = sorted(full[l])
        if not coupled[l] and len(k) < n:
            want = min(n, -(-len(k) // multiple) * multiple)
            ks = set(k)
            k = sorted(ks | set([u for u in range(n) if u not in ks][:want - len(k)]))
        out[l] = k
    return out


def prepare_pruned(teacher, kept, pad=1):
    """Sliced model for one row's kept units {layer: [units]} (layers absent = unpruned).
    Returns dict(model, rmask, all_ones, widths, coupled_pruned)."""
    specs = get_specs(teacher)
    sizes = [s["producer"].weight.shape[0] for s in specs]
    coupled = [bool(s["coupled"]) for s in specs]
    kept = {int(l): [int(u) for u in v] for l, v in kept.items()}
    full = {l: kept.get(l, list(range(n))) for l, n in enumerate(sizes)}
    full = pad_kept(full, sizes, coupled, pad)
    mask = mask_from_kept(full, sizes, device=next(teacher.parameters()).device)
    sliced, sl = slice_model(teacher, full)
    rmask = reduce_mask(mask, sizes, sl, full)
    widths = [len(full[l]) if l in set(sl) else sizes[l] for l in range(len(sizes))]
    pruned = [l for l in range(len(sizes)) if len(full[l]) < sizes[l]]
    return {"model": sliced.eval(), "rmask": rmask, "all_ones": bool((rmask == 1).all()), "widths": widths,
            "n_pruned_layers": len(pruned), "not_mult8": sum(widths[l] % 8 != 0 for l in pruned),
            "coupled_pruned": [l for l in pruned if coupled[l]]}


def timing_fn(info, path):
    """(forward fn, resolved path) for a prepared row."""
    m, rmask = info["model"], info["rmask"]
    if path == "auto":
        path = "plain" if info["all_ones"] else "masked"
    if path == "plain":
        if not info["all_ones"]:
            raise ValueError("plain timing path needs an all-ones rmask (coupled units are masked, not removed)")
        return m, "plain"
    return (lambda x: m.forward_with_mask(x, rmask)), path


def build_pruned(teacher, kept, pad=1, path="auto"):
    """(sliced model, forward fn used for timing) for one row's kept units."""
    info = prepare_pruned(teacher, kept, pad)
    return info["model"], timing_fn(info, path)[0]


def _ctx(device, dtype):
    return torch.autocast(device.type, dtype=dtype) if dtype is not None else torch.no_grad()


@torch.no_grad()
def throughput(fn, shape, batch, device, dtype, warmup=50, iters=200):
    """(median ms per batch, images/s) on random input (single model; kept for callers of the v1 API)."""
    s = time_rounds({"m": fn}, shape, batch, device, dtype, warmup, iters, 1)["m"]
    return s["ms"], s["img_s"]


@torch.no_grad()
def time_rounds(fns, shape, batch, device, dtype, warmup, iters, repeats):
    """{name: stats} for several forward fns timed in interleaved rounds."""
    x = torch.randn(batch, *shape, device=device)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    per_round = {k: [] for k in fns}
    per_iter = {k: [] for k in fns}
    with _ctx(device, dtype):
        for fn in fns.values():
            for _ in range(warmup):
                fn(x)
            sync()
        for _ in range(repeats):
            for k, fn in fns.items():
                ts = []
                sync()
                for _ in range(iters):
                    t = time.perf_counter()
                    fn(x)
                    sync()
                    ts.append(1000.0 * (time.perf_counter() - t))
                per_round[k].append(float(np.median(ts)))
                per_iter[k] += ts
    out = {}
    for k in fns:
        r, it = np.asarray(per_round[k]), np.asarray(per_iter[k])
        ms = float(np.median(r))
        out[k] = {"ms": ms, "img_s": 1000.0 * batch / ms, "ms_p10": float(np.percentile(r, 10)),
                  "ms_p90": float(np.percentile(r, 90)), "ms_min": float(r.min()), "ms_max": float(r.max()),
                  "iter_ms_p10": float(np.percentile(it, 10)), "iter_ms_p90": float(np.percentile(it, 90)),
                  "ms_rounds": [float(v) for v in r]}
    return out


def raise_recompile_limit(n):
    """All sliced models share their class's forward code object, and torch._dynamo caches compiled graphs per code
    object (recompile_limit, 8 by default). With more than 8 (model, batch, dtype) graphs dynamo silently falls back
    to eager for the rest, which made late rows of a v1 run look slow with compile on. Returns the limit set."""
    import torch._dynamo.config as dc
    n = max(64, int(n))
    for k in ("recompile_limit", "cache_size_limit"):
        if hasattr(dc, k):
            setattr(dc, k, max(getattr(dc, k), n))
    for k in ("accumulated_recompile_limit", "accumulated_cache_size_limit"):
        if hasattr(dc, k):
            setattr(dc, k, max(getattr(dc, k), 4 * n))
    return n


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True, choices=sorted(NUM_CLASSES))
    p.add_argument("--kept", required=True, help="--dump_kept JSON of a suite run")
    p.add_argument("--rows", nargs="+", default=None, help="'<config>|<target>' keys to time (default all)")
    p.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 256])
    p.add_argument("--dtypes", nargs="+", default=["fp16"], choices=["fp32", "fp16", "bf16"])
    p.add_argument("--compile", nargs="+", default=["off", "on"], choices=["off", "on"])
    p.add_argument("--warmup", type=int, default=50)
    p.add_argument("--iters", type=int, default=200, help="timed iterations per round")
    p.add_argument("--repeats", type=int, default=5, help="timing rounds (median / p10 / p90 over round medians)")
    p.add_argument("--timing_path", default="auto", choices=PATHS)
    p.add_argument("--pad", type=int, nargs="+", default=[1],
                   help="width variants: 1 = exact kept widths, 8 = sliced widths rounded up to a multiple of 8")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    teacher = build_model(a.model, num_classes=NUM_CLASSES[a.dataset], in_dim=3).to(device).eval()
    n_units = sum(s["producer"].weight.shape[0] for s in get_specs(teacher))
    ones = torch.ones(n_units, device=device)
    kept_all = json.load(open(a.kept))
    rows = a.rows or sorted(kept_all)
    # name -> (module, fn, teacher row it is compared with)
    models = {"teacher": (teacher, teacher, "teacher")}
    info_out = {}
    x_chk = torch.randn(2, *INPUT[a.dataset], device=device)
    for pad in a.pad:
        for r in rows:
            name = r if pad == 1 else f"{r} [pad{pad}]"
            info = prepare_pruned(teacher, kept_all[r], pad)
            path = a.timing_path
            if path == "legacy":
                fn, used, tref = (lambda x, m=info["model"], rm=info["rmask"]: m.forward_with_mask(x, rm)), "legacy", \
                    "teacher"
            else:
                fn, used = timing_fn(info, path)
                tref = "teacher" if used == "plain" else "teacher_masked"
            with torch.no_grad():  # the timed fn must compute what forward_with_mask computes (fp32)
                diff = float((fn(x_chk) - info["model"].forward_with_mask(x_chk, info["rmask"])).abs().max())
            models[name] = (info["model"], fn, tref)
            info_out[name] = {"timing_path": used, "rmask_all_ones": info["all_ones"], "pad": pad,
                              "coupled_pruned_layers": info["coupled_pruned"], "n_pruned_layers": info["n_pruned_layers"],
                              "widths_not_mult8": info["not_mult8"], "max_abs_diff_vs_masked": diff}
    if any(v[2] == "teacher_masked" for v in models.values()):
        models["teacher_masked"] = (teacher, (lambda x: teacher.forward_with_mask(x, ones)), "teacher_masked")
    dt = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}
    limit = raise_recompile_limit(2 * len(models) * len(a.batch_sizes) * len(a.dtypes)) if "on" in a.compile else None
    res = {"model": a.model, "dataset": a.dataset, "kept": a.kept, "device": torch.cuda.get_device_name(device)
           if device.type == "cuda" else "cpu", "torch": torch.__version__, "rows": {},
           "bench_version": 2, "timing": {"warmup": a.warmup, "iters": a.iters, "repeats": a.repeats,
                                          "timing_path": a.timing_path, "pad": a.pad, "compile_dynamic": False,
                                          "dynamo_recompile_limit": limit,
                                          "interleaved": True},
           "row_info": info_out}
    for name, (mod, fn, tref) in models.items():
        out = res["rows"].setdefault(name, {})
        if name not in ("teacher", "teacher_masked"):
            out["params"] = int(sum(q.numel() for q in mod.parameters()))
            out.update({k: info_out[name][k] for k in ("timing_path", "rmask_all_ones", "pad")})
        out["teacher_row"] = tref
    for comp in a.compile:
        fns = {n: (torch.compile(fn, dynamic=False) if comp == "on" else fn) for n, (_, fn, _) in models.items()}
        for d in a.dtypes:
            for b in a.batch_sizes:
                st = time_rounds(fns, INPUT[a.dataset], b, device, dt[d], a.warmup, a.iters, a.repeats)
                for name, s in st.items():
                    res["rows"][name][f"{d}|compile_{comp}|b{b}"] = s
                    print(f"{name:48s} {d} compile={comp} b={b}: {s['ms']:8.3f} ms "
                          f"[p10 {s['ms_p10']:.3f} p90 {s['ms_p90']:.3f}] {s['img_s']:10.1f} img/s", flush=True)
    for name, out in res["rows"].items():
        t = res["rows"][out["teacher_row"]]
        for k, v in list(out.items()):
            if isinstance(v, dict) and k in t:
                v["speedup"] = t[k]["ms"] / v["ms"]
                v["speedup_p10"] = t[k]["ms"] / v["ms_p90"]  # conservative: slow pruned round vs median teacher
                v["speedup_p90"] = t[k]["ms"] / v["ms_p10"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    return res


if __name__ == "__main__":
    main()
