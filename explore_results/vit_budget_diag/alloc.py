"""
Offline allocation diagnosis for the transformer sensitivity budget (explore_results/VIT_BUDGET_SEQ.md).

Recomputes the per-block MLP keep ratios of the "sens" rows from the sensitivity profiles stored in the vit
suite.jsons (no GPU, no data), for the original allocator and the profile-conditioning fixes, and reports
untouched blocks (keep 1.0), starved blocks (keep < 0.3), the minimum keep ratio and the seed-to-seed spread.

    python explore_results/vit_budget_diag/alloc.py --root ../CMI-dev/results
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.models.registry import build_model  # noqa: E402
from src.utils import budget as BUD  # noqa: E402
from src.utils.structure import CostModel  # noqa: E402
from src.utils.vit_prune import mlp_counts  # noqa: E402

MODELS = ["deit_t", "deit_s", "deit_b", "vit_b_16"]
VARIANTS = {"orig": (None, 0.0), "fixB [floor]": ("auto", 0.0), "fixA [floor+min0.3]": ("auto", 0.3)}
TARGETS = {"mlp": [20.0, 30.0, 40.0, 50.0, 60.0], "flops": [20.0, 30.0, 40.0]}


def counts_for(cost, prunable, metric, target, sens, floor, mink):
    if metric == "mlp":
        return mlp_counts(cost, prunable, target, "sens", sens, "greedy", floor=floor, min_keep=mink)
    return BUD.greedy_counts(cost, "flops", target, sens, floor=floor, min_keep=mink)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--json_out", default=None)
    a = ap.parse_args()
    out = {}
    for m in a.models:
        cost = CostModel(build_model(m, num_classes=1000, pretrained=False), (3, 224, 224))
        sizes = cost.sizes
        for metric in ("mlp", "flops"):
            prunable = BUD.prunable_layers(cost, metric)
            sens_by_seed, floors = {}, {}
            for s in range(3):
                p = os.path.join(a.root, f"{m}_imagenet_seed{s}", f"vit_{metric}", "suite.json")
                if not os.path.exists(p):
                    continue
                st = json.load(open(p))
                key = [k for k in st["sensitivity"] if k.startswith("lsq_s1.0")][0]
                sens = {int(l): {float(r): v for r, v in c.items()} for l, c in st["sensitivity"][key].items()}
                sens_by_seed[s] = {l: sens[l] for l in prunable}
                fl = BUD.sensitivity_floor(sens_by_seed[s], prunable)
                kl5 = np.median([sens[l][0.5] for l in prunable])
                kl9 = [sens[l][0.9] for l in prunable]
                floors[s] = (fl, float(kl5), float(np.median(kl9)))
            print(f"\n=== {m} / {metric}: floor(auto) vs median KL(0.5), median KL(0.9) per seed: "
                  + ", ".join(f"s{s}: {f:.2e} / {k5:.2e} / {k9:.2e}" for s, (f, k5, k9) in floors.items()))
            for t in TARGETS[metric]:
                for vname, (floor, mink) in VARIANTS.items():
                    keeps = []
                    for s, sens in sens_by_seed.items():
                        c = counts_for(cost, prunable, metric, t, sens, floor, mink)
                        keeps.append([c[l] / sizes[l] for l in prunable])
                    K = np.array(keeps)
                    if not len(K):
                        continue
                    untouched = (K > 0.999).sum(1)
                    starved = (K < 0.3 - 0.02).sum(1)  # < 0.28: below the 0.3 keep floor beyond match_flops rounding
                    spread = float(K.std(0, ddof=1).mean()) if len(K) > 1 else 0.0
                    row = dict(untouched=untouched.tolist(), starved=starved.tolist(), min_keep=K.min(1).round(3).tolist(),
                               seed_spread=round(spread, 3), keep=K.round(2).tolist())
                    out[f"{m}|{metric}|{t:g}|{vname}"] = row
                    print(f"  {t:4.0f}% {vname:22s} untouched/{len(prunable)} {untouched.tolist()}  starved(<0.28) "
                          f"{starved.tolist()}  min keep {K.min(1).round(2).tolist()}  seed spread (mean per-block std) "
                          f"{spread:.3f}")
                    if vname == "orig":
                        print("        keep per block (seed 0): " + " ".join(f"{k:.2f}" for k in K[0]))
                    if vname.startswith("fixA"):
                        print("        keep per block (seed 0): " + " ".join(f"{k:.2f}" for k in K[0]))
    if a.json_out:
        json.dump(out, open(a.json_out, "w"), indent=1)


if __name__ == "__main__":
    main()
