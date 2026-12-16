"""Throughput of sliced (pruned) models against their teacher: batch sizes x fp32/fp16 x torch.compile off/on.

The pruned architectures come from the suite's --dump_kept JSON ({'<config>|<target>': {layer: [kept units]}}); only
the per-layer widths matter for speed, so the teacher is built with random weights (no checkpoint, no data). Coupled
layers (residual stream) keep their full width and are masked exactly as in the suite (forward_with_mask).

    python experiments/latency_bench.py --model tv_resnet50 --dataset imagenet \\
        --kept results/tv_resnet50_imagenet_seed0/main_flops_pbn_lat/kept.json --out results/latency/h200_tv_resnet50.json

explore_results/CAMPAIGN_WINTER.md (batch latency, review item E8)."""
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


def build_pruned(teacher, kept):
    """(sliced model, forward fn) for one row's kept units {layer: [units]} (layers absent = unpruned)."""
    sizes = [s["producer"].weight.shape[0] for s in get_specs(teacher)]
    kept = {int(l): [int(u) for u in v] for l, v in kept.items()}
    full = {l: kept.get(l, list(range(n))) for l, n in enumerate(sizes)}
    mask = mask_from_kept(full, sizes, device=next(teacher.parameters()).device)
    sliced, sl = slice_model(teacher, full)
    rmask = reduce_mask(mask, sizes, sl, full)
    return sliced.eval(), (lambda x: sliced.forward_with_mask(x, rmask))


@torch.no_grad()
def throughput(fn, shape, batch, device, dtype, warmup=10, iters=50):
    """(median ms per batch, images/s) on random input."""
    x = torch.randn(batch, *shape, device=device)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    ctx = (lambda: torch.autocast(device.type, dtype=dtype)) if dtype is not None else torch.no_grad
    with ctx():
        for _ in range(warmup):
            fn(x)
        sync()
        ts = []
        for _ in range(iters):
            t = time.perf_counter()
            fn(x)
            sync()
            ts.append(1000.0 * (time.perf_counter() - t))
    ms = float(np.median(ts))
    return ms, 1000.0 * batch / ms


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True, choices=sorted(NUM_CLASSES))
    p.add_argument("--kept", required=True, help="--dump_kept JSON of a suite run")
    p.add_argument("--rows", nargs="+", default=None, help="'<config>|<target>' keys to time (default all)")
    p.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 256])
    p.add_argument("--dtypes", nargs="+", default=["fp16"], choices=["fp32", "fp16", "bf16"])
    p.add_argument("--compile", nargs="+", default=["off", "on"], choices=["off", "on"])
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    teacher = build_model(a.model, num_classes=NUM_CLASSES[a.dataset], in_dim=3).to(device).eval()
    kept_all = json.load(open(a.kept))
    rows = a.rows or sorted(kept_all)
    models = {"teacher": (teacher, teacher)}
    for r in rows:
        models[r] = build_pruned(teacher, kept_all[r])
    dt = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}
    res = {"model": a.model, "dataset": a.dataset, "kept": a.kept, "device": torch.cuda.get_device_name(device)
           if device.type == "cuda" else "cpu", "torch": torch.__version__, "rows": {}}
    for name, (mod, fn) in models.items():
        out = res["rows"].setdefault(name, {})
        if name != "teacher":
            out["params"] = int(sum(q.numel() for q in mod.parameters()))
        for comp in a.compile:
            f = torch.compile(fn) if comp == "on" else fn
            for d in a.dtypes:
                for b in a.batch_sizes:
                    ms, ips = throughput(f, INPUT[a.dataset], b, device, dt[d], a.warmup, a.iters)
                    out[f"{d}|compile_{comp}|b{b}"] = {"ms": ms, "img_s": ips}
                    print(f"{name:40s} {d} compile={comp} b={b}: {ms:8.3f} ms  {ips:10.1f} img/s", flush=True)
    t = res["rows"]["teacher"]
    for name, out in res["rows"].items():
        for k, v in list(out.items()):
            if isinstance(v, dict) and k in t:
                v["speedup"] = t[k]["ms"] / v["ms"]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    return res


if __name__ == "__main__":
    main()
