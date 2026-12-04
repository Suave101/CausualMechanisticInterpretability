"""Offline allocator variants from stored sensitivity curves (no GPU, no data).
usage: python explore_results/budget_diag/variants.py <results_root> [run ...]
Per run/target/variant: untouched layers, min keep, #layers kept <= 0.3, mean keep of conv1 (1x1 reduce) vs conv2
(3x3) for bottlenecks, and the seed-to-seed spread of the keep-ratio vectors (mean |delta| between seeds)."""
import json, os, sys, itertools, numpy as np
sys.path.insert(0, os.getcwd())
from src.models.registry import build_model
from src.utils.structure import CostModel
from src.utils import budget as BUD

R = sys.argv[1]
RUNS = sys.argv[2:] or ["tv_resnet50_imagenet", "tv_resnet18_imagenet", "resnet56_cifar10", "resnet56_cifar100",
                        "resnet18_cifar10", "vgg16_cifar10", "vgg16_cifar100"]
KEY = "lsq_s1.0_w0.5_kl_r0.001_bnfull_p256_c2048"
VARIANTS = {
    "greedy": dict(fn="greedy"),
    "dp": dict(fn="dp"),
    "g-floor": dict(fn="greedy", floor="auto"),
    "g-cap30": dict(fn="greedy", min_keep=0.3),
    "g-fl+c30": dict(fn="greedy", floor="auto", min_keep=0.3),
    "g-fl+c20": dict(fn="greedy", floor="auto", min_keep=0.2),
    "dp-fl+c30": dict(fn="dp", floor="auto", min_keep=0.3),
}
models = {}
for base in RUNS:
    seeds = [s for s in range(3) if os.path.exists(f"{R}/{base}_seed{s}/main_flops/suite.json")]
    if not seeds:
        continue
    mname = base.rsplit("_", 1)[0]
    ds = base.rsplit("_", 1)[1]
    ncls = 1000 if ds == "imagenet" else (100 if ds == "cifar100" else 10)
    m = build_model(mname, num_classes=ncls) if ds == "imagenet" else build_model(mname, num_classes=ncls, in_dim=64)
    cost = CostModel(m, (3, 224, 224) if ds == "imagenet" else (3, 32, 32))
    names = {}
    for n, mod in m.named_modules():
        for l, sp in enumerate(cost.specs):
            if sp["producer"] is mod:
                names[l] = n
    layers = BUD.prunable_layers(cost, "flops")
    sens_by_seed = {}
    for s in seeds:
        st = json.load(open(f"{R}/{base}_seed{s}/main_flops/suite.json"))
        sens_by_seed[s] = {int(l): {float(r): v for r, v in c.items()} for l, c in st["sensitivity"][KEY].items()}
        targets = st["config"]["targets"]
    F = {s: BUD.sensitivity_floor(sens_by_seed[s], layers) for s in seeds}
    print(f"\n######## {base} seeds {seeds}  floor(auto) per seed {[round(F[s], 4) for s in seeds]}  "
          f"layers {len(layers)}")
    c1 = [l for l in layers if names[l].endswith("conv1")]
    c2 = [l for l in layers if names[l].endswith("conv2")]
    for t in targets:
        u = BUD.uniform_counts(cost, "flops", t)
        q = np.mean([u[l] / cost.sizes[l] for l in layers])
        print(f"  target {t}%: uniform keep {q:.2f}")
        for vn, v in VARIANTS.items():
            kw = {k: x for k, x in v.items() if k != "fn"}
            fn = BUD.dp_counts if v["fn"] == "dp" else BUD.greedy_counts
            vecs = []
            for s in seeds:
                c = fn(cost, "flops", t, sens_by_seed[s], **kw)
                vecs.append(np.array([c[l] / cost.sizes[l] for l in layers]))
            r = vecs[0]
            spread = np.mean([np.abs(a - b).mean() for a, b in itertools.combinations(vecs, 2)]) if len(vecs) > 1 else float("nan")
            fl = 100 * BUD.macs_of(cost, c) / cost.full["macs"]
            extra = ""
            if c1 and c2 and "resnet50" in base:
                extra = f" conv1 {np.mean([r[layers.index(l)] for l in c1]):.2f} conv2 {np.mean([r[layers.index(l)] for l in c2]):.2f}"
            print(f"    {vn:10s} flops {fl:5.1f}% untouched {int((r >= 0.999).sum()):2d} min {r.min():.2f} "
                  f"<=0.3: {int((r <= 0.301).sum()):2d}  seed-spread {spread:.3f}{extra}")
