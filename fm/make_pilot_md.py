"""Render the FM-1 pilot tables (markdown) from the JSON outputs.

    python -m fm.make_pilot_md --pilot RUNS/pilot_mlp5_seed0.json [--linna RUNS/pilot_mlp5_seed0_linna.json]
"""
import argparse
import json

NAMES = {"ours": "Ours (Causal + LSQ + budget, s=1)", "deepabstract": "DeepAbstract", "linna": "LiNNA (variance, L2)"}


def table(rows):
    L = ["| method | target | units kept | agr. % | eps | delta CROWN med | delta alpha-CROWN mean / med / p90 | PGD lb med | "
         "alpha/PGD med | Top-1 cert % (CROWN/alpha) | PGD disagree % | undecided % | alpha ms/prop (batched) | "
         "single prop s (CROWN / alpha) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = {"ours": 0, "linna": 1, "deepabstract": 2}
    for r in sorted(rows, key=lambda r: (-r["target_pct_units"], r["eps"], order.get(r["method"], 9))):
        da = r["delta_alpha-CROWN"]
        L.append(f"| {NAMES.get(r['method'], r['method'])} | {r['target_pct_units']:.0f}% | {r['pct_units_kept']:.1f}% | "
                 f"{r['agreement']:.2f} | {r['eps']} | {r['delta_CROWN']['median']:.3f} | "
                 f"{da['mean']:.3f} / {da['median']:.3f} / {da['p90']:.3f} | {r['pgd_lb']['median']:.3f} | "
                 f"{r['tightness_ratio_alpha_over_pgd']['median']:.2f} | "
                 f"{r['top1_cert_pct_CROWN']:.0f} / {r['top1_cert_pct_alpha-CROWN']:.0f} | {r['pgd_disagree_pct']:.0f} | "
                 f"{r['top1_undecided_pct']:.0f} | {1e3 * r['time_delta_alpha-CROWN_batched_per_prop_s']:.0f} | "
                 f"{r['time_single_prop_s']['CROWN']:.2f} / {r['time_single_prop_s']['alpha-CROWN']:.1f} |")
    return "\n".join(L)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", required=True)
    p.add_argument("--linna", default=None)
    a = p.parse_args(argv)
    d = json.load(open(a.pilot))
    rows = list(d["rows"])
    if a.linna:
        rows += json.load(open(a.linna))["rows"]
    print(table(rows))
    print()
    print("Teacher certified robust (alpha-CROWN, same points):", d.get("teacher_robust_pct"))
    print("Soundness violations (PGD > certified, or certified Top-1 with a PGD disagreement):",
          sum(sum(r["soundness_violations"].values()) + r["top1_soundness_violations"] for r in rows))


if __name__ == "__main__":
    main()
