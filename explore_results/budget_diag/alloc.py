"""Re-run the FLOPs allocators offline from stored sensitivity curves; print per-layer keep ratios."""
import json, os, sys, numpy as np
sys.path.insert(0, os.getcwd())
from src.models.registry import build_model
from src.utils.structure import CostModel
from src.utils import budget as BUD

R, run, model_name = sys.argv[1], sys.argv[2], sys.argv[3]
key = "lsq_s1.0_w0.5_kl_r0.001_bnfull_p256_c2048"
s = json.load(open(f"{R}/{run}/main_flops/suite.json"))
ncls = 1000 if "imagenet" in run else (100 if "cifar100" in run else 10)
m = build_model(model_name, num_classes=ncls) if "imagenet" in run else build_model(model_name, num_classes=ncls, in_dim=64)
shape = (3, 224, 224) if "imagenet" in run else (3, 32, 32)
cost = CostModel(m, shape)
sens = {int(l): {float(r): v for r, v in c.items()} for l, c in s["sensitivity"][key].items()}
layers = BUD.prunable_layers(cost, "flops")
names = [n for n, mod in m.named_modules() if mod in [sp["producer"] for sp in cost.specs]]
spec_names = {}
for n, mod in m.named_modules():
    for l, sp in enumerate(cost.specs):
        if sp["producer"] is mod:
            spec_names[l] = n
F = min(sens[l][0.9] for l in layers)
floor_sub = {l: {r: (0.0 if r >= 1.0 else max(0.0, v - F)) for r, v in c.items()} for l, c in sens.items()}
print(run, "floor F=min KL(0.9) =", round(F, 4))
targets = s["config"]["targets"]
for t in targets:
    plans = {"uniform": BUD.uniform_counts(cost, "flops", t),
             "greedy": BUD.greedy_counts(cost, "flops", t, sens),
             "dp": BUD.dp_counts(cost, "flops", t, sens),
             "greedy-F": BUD.greedy_counts(cost, "flops", t, floor_sub),
             "dp-F": BUD.dp_counts(cost, "flops", t, floor_sub)}
    print(f"\n== target {t}% FLOPs reduction; flops_pct:",
          {k: round(100 * BUD.macs_of(cost, c) / cost.full['macs'], 1) for k, c in plans.items()})
    print(f"{'layer':22s} {'n':>5s} " + " ".join(f"{k:>9s}" for k in plans) + "  KL(.9) KL(.5) KL(.3) KL(.1)")
    for l in layers:
        row = " ".join(f"{plans[k][l] / cost.sizes[l]:9.2f}" for k in plans)
        c = sens[l]
        print(f"{spec_names[l]:22s} {cost.sizes[l]:5d} {row}  {c[0.9]:.3f} {c[0.5]:.3f} {c[0.3]:.3f} {c[0.1]:.3f}")
    for k, c in plans.items():
        r = np.array([c[l] / cost.sizes[l] for l in layers])
        print(f"  {k:9s} untouched {int((r >= 0.999).sum()):2d}/{len(layers)}  min keep {r.min():.2f}  <=0.3: {int((r <= 0.3).sum())}"
              f"  sum-KL(interp) {sum(np.interp(c[l]/cost.sizes[l], sorted(sens[l]), [sens[l][x] for x in sorted(sens[l])]) for l in layers):.3f}")
