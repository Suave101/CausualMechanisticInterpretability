"""ResNet-50 / ImageNet: original vs corrected sensitivity budget, against the best uniform-ratio baselines.

Reads results/aggregate/summary.json only (no new runs) and writes results/fig_r50_budget_fix.png.
Plots zero-shot top-1 accuracy (mean +- std over 3 calibration seeds) against FLOPs kept for:
  ours with the original budget          "Causal + LSQ + budget (s=1)"            [+ seq]
  ours with the corrected budget         "Causal + LSQ + budget (s=1) [floor+min0.3]" (and "+ seq [floor+min0.3]")
  best uniform-ratio baselines           "FPGM + LSQ (uniform)" (best at 44/54%), "ThiNet + LSQ (uniform) + seq" (best at 63%)
Usage (from CMI-dev): python experiments/plot_r50_budget_fix.py [--summary results/aggregate/summary.json] [--out results/fig_r50_budget_fix.png]
"""
import argparse
import json

import numpy as np

GROUP = "tv_resnet50|imagenet|flops"
SERIES = [
    # (config, label, colour, linestyle, marker, linewidth)
    ("Causal + LSQ + budget (s=1) [floor+min0.3]", "Ours, corrected budget", "black", "-", "o", 2.4),
    ("Causal + LSQ + budget (s=1) + seq [floor+min0.3]", "Ours, corrected budget + seq. refit", "black", "--", "o", 1.6),
    ("Causal + LSQ + budget (s=1)", "Ours, original budget", "#b8b6b0", "-", "s", 1.6),
    ("Causal + LSQ + budget (s=1) + seq", "Ours, original budget + seq. refit", "#b8b6b0", "--", "s", 1.6),
    ("FPGM + LSQ (uniform)", "FPGM + LSQ, uniform ratio", "#9467bd", "-", "^", 1.4),
    ("ThiNet + LSQ (uniform) + seq", "ThiNet + LSQ, uniform ratio + seq. refit", "#0e5a6b", "--", "v", 1.4),
]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summary", default="results/aggregate/summary.json")
    p.add_argument("--out", default="results/fig_r50_budget_fix.png")
    a = p.parse_args(argv)
    S = json.load(open(a.summary))
    G = S["groups"][GROUP]["configs"]
    teacher = float(np.mean(list(S["teacher"]["tv_resnet50|imagenet"].values())))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e5e1", "legend.frameon": False, "savefig.dpi": 200})
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    ax.axhline(teacher, color="#8a8984", ls=":", lw=1)
    ax.text(36.2, teacher - 1.0, f"teacher {teacher:.1f}%", fontsize=7, color="#6b6a66", va="top")
    for cfg, lab, col, ls, mk, lw in SERIES:
        C = G[cfg]
        pts = sorted((C[t]["flops_pct"][0], C[t]["zs_acc"][0], C[t]["zs_acc"][1]) for t in C)
        x, y, s = np.array(pts).T
        ax.errorbar(x, y, yerr=s, color=col, ls=ls, marker=mk, ms=4, lw=lw, capsize=2, label=lab,
                    zorder=4 if col == "black" else 3)
    ax.set_xlabel("FLOPs kept (%)")
    ax.set_ylabel("Zero-shot top-1 accuracy (%)")
    ax.set_xlim(35, 58)
    ax.set_ylim(0, 80)
    ax.set_title("ResNet-50 / ImageNet: original vs corrected budget")
    ax.legend(fontsize=6.5, loc="lower right", handlelength=2.6)
    fig.tight_layout()
    fig.savefig(a.out, metadata={"Software": None})
    plt.close(fig)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
