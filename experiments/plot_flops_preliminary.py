# experiments/plot_flops_preliminary.py
"""
Plots zero-shot accuracy and teacher agreement against FLOPs kept for every row of the given
suite.json files (FLOPs-budget suites). Used for the preliminary ResNet-56/CIFAR-10 figure in
results/restructuring_paper.tex. Reads only; never modifies the inputs.

Example (from CMI-dev):
    python experiments/plot_flops_preliminary.py \
        C:\\Users\\adoyle2025\\CMI-exp\\results\\resnet56_cifar10_seed0\\main_flops\\suite.json \
        --out results\\resnet56_cifar10_flops_preliminary.png
"""
import argparse
import json
from collections import defaultdict


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("suites", nargs="+", help="suite.json files (same model/dataset)")
    p.add_argument("--out", required=True)
    p.add_argument("--title", default=None)
    args = p.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e5e1", "legend.frameon": False,
                         "savefig.dpi": 200})

    rows = defaultdict(list)  # config -> [(flops_pct, acc, agr, target, seed)]
    teachers, names = [], set()
    for fn in args.suites:
        with open(fn) as f:
            S = json.load(f)
        if S.get("budget_metric") != "flops":
            continue
        names.add((S["model"], S["dataset"]))
        teachers.append(S["teacher_acc"])
        for r in S.get("results", []):
            if not r.get("sane", True):
                continue
            rows[r["config"]].append((r["flops_pct"], r["zs_acc"], r["zs_agr"], r["target"], S["seed"]))
    if not rows:
        raise SystemExit("no FLOPs-budget rows found")

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.2))
    for cfg, pts in rows.items():
        pts.sort()
        x = [p[0] for p in pts]
        seeds = sorted({p[4] for p in pts})
        lab = f"{cfg} (seed{'s' if len(seeds) > 1 else ''} {','.join(map(str, seeds))})"
        axes[0].plot(x, [p[1] for p in pts], marker="o", ms=4, lw=1.8, label=lab)
        axes[1].plot(x, [p[2] for p in pts], marker="o", ms=4, lw=1.8, label=lab)
        for p_ in (pts if len(rows) <= 2 else []):  # value labels only when few lines
            axes[0].annotate(f"{p_[1]:.1f}", (p_[0], p_[1]), textcoords="offset points", xytext=(4, -10), fontsize=7)
            axes[1].annotate(f"{p_[2]:.1f}", (p_[0], p_[2]), textcoords="offset points", xytext=(4, -10), fontsize=7)
    t = sum(teachers) / len(teachers)
    axes[0].axhline(t, color="#8a8984", ls="--", lw=1, label=f"teacher ({t:.2f}%)")
    axes[0].set_ylabel("Zero-shot test accuracy (%)")
    axes[1].set_ylabel("Agreement with teacher (%)")
    for ax in axes:
        ax.set_xlabel("FLOPs kept (%)")
        xs = [p[0] for v in rows.values() for p in v]
        ax.set_xlim(min(xs) - 5, max(xs) + 5)
        ax.margins(y=0.12)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, loc="lower center", ncol=3)
    if args.title or names:
        fig.suptitle(args.title or " / ".join(f"{m} / {d}" for m, d in sorted(names)), fontsize=9)
    fig.tight_layout(rect=(0, 0.22, 1, 1))
    fig.savefig(args.out)
    print(f"wrote {args.out} ({sum(len(v) for v in rows.values())} rows from {len(args.suites)} file(s))")


if __name__ == "__main__":
    main()
