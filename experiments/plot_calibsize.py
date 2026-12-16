"""
Calibration-size sweep figure (explore_results/CALIBSIZE_PLAN.md): one figure per (model, dataset), one panel per
pruning budget; x = total calibration images N (log scale), y = zero-shot top-1 accuracy (mean +- std over calibration
seeds), one line per method, dashed line = teacher.

    python experiments/plot_calibsize.py                         # results/**/calibsize/*/suite.json -> results/aggregate/calibsize
    python experiments/plot_calibsize.py --roots results --out results/aggregate/calibsize --extend_to 8192

Reads the suite.json files of --calib_total runs directly (config.calib_total.n). Methods:
  ours            "Causal + LSQ + budget (s=1)" without the sequential refit
  ours + refit    the same row from a --seq_refit run
  baseline        "ThiNet + LSQ (budget)" (CNNs) or "DVBP + OB2C ..." (transformers)
--extend_to N_max: a family whose sweep stops at its saturation point (every calibration consumer already at its
default; larger N is identical by construction) gets a dotted continuation of its last point up to N_max.
Writes calibsize_<model>_<dataset>.{pdf,png} and calibsize_summary.json (mean, std, seeds per cell).
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

OURS = "Causal + LSQ + budget (s=1)"
DISPLAY = {"deit_t": "DeiT-T", "deit_s": "DeiT-S", "deit_b": "DeiT-B", "vit_b_16": "ViT-B/16", "tv_resnet50": "ResNet-50",
           "resnet56": "ResNet-56", "cifar10": "CIFAR-10", "imagenet": "ImageNet"}
STYLE = {"ours": ("black", "o", "-", "Ours"), "ours + refit": ("black", "s", "--", "Ours + seq. refit"),
         "ThiNet": ("#1f77b4", "^", "-", "ThiNet + LSQ (budget)"), "DVBP": ("#d62728", "^", "-", "DVBP + OB$^2$C (global)")}
BUDGET_LABEL = {"mlp": "{t:g}% MLP neurons removed", "flops": "{t:g}% FLOPs reduction", "units": "{t:g}% units kept"}


def method_of(row_config, seq):
    if row_config == OURS:
        return "ours + refit" if seq else "ours"
    if seq:
        return None
    if row_config.startswith("ThiNet + LSQ (budget)"):
        return "ThiNet"
    if row_config.startswith("DVBP + OB2C"):
        return "DVBP"
    return None


def load(roots):
    """{(model, dataset, metric): {"cells": {(method, target): {N: {seed: acc}}}, "teacher": {seed: acc}}}"""
    G = defaultdict(lambda: {"cells": defaultdict(lambda: defaultdict(dict)), "teacher": {}})
    for root in roots:
        for p in sorted(glob.glob(os.path.join(root, "**", "suite.json"), recursive=True)):
            try:
                st = json.load(open(p))
            except (OSError, json.JSONDecodeError) as e:
                print(f"skipping {p}: {e}")
                continue
            cfg = st.get("config", {})
            ct = cfg.get("calib_total")
            if not ct or cfg.get("smoke"):
                continue
            g = G[(st["model"], st["dataset"], st.get("budget_metric", "flops"))]
            seed = ct.get("seed", st["seed"])
            g["teacher"][st["seed"]] = st["teacher_acc"]
            seq = cfg.get("seq_refit")
            for r in st.get("results", []):
                m = method_of(r["config"], seq)
                if m is not None and "zs_acc" in r:
                    g["cells"][(m, float(r["target"]))][int(ct["n"])][seed] = r["zs_acc"]
    return G


def summarize(G):
    out = {}
    for (model, ds, metric), g in G.items():
        cells = {}
        for (m, t), byn in g["cells"].items():
            for n, seeds in byn.items():
                v = np.array(list(seeds.values()), dtype=float)
                cells.setdefault(m, {}).setdefault(f"{t:g}", {})[str(n)] = {
                    "mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "seeds": sorted(seeds)}
        tv = np.array(list(g["teacher"].values()), dtype=float)
        out[f"{model}|{ds}|{metric}"] = {"model": model, "dataset": ds, "budget_metric": metric,
                                         "teacher": float(tv.mean()) if len(tv) else None, "methods": cells}
    return out


def plot(summary, out_dir, extend_to=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e5e1", "legend.frameon": False, "savefig.dpi": 200})
    made = []
    for key, S in sorted(summary.items()):
        targets = sorted({float(t) for m in S["methods"].values() for t in m})
        if not targets:
            continue
        fig, axes = plt.subplots(1, len(targets), figsize=(3.3 * len(targets), 2.9), sharey=False, squeeze=False)
        all_n = sorted({int(n) for m in S["methods"].values() for c in m.values() for n in c})
        for ax, t in zip(axes[0], targets):
            for m in ("ours", "ours + refit", "ThiNet", "DVBP"):
                cell = S["methods"].get(m, {}).get(f"{t:g}")
                if not cell:
                    continue
                col, mk, ls, label = STYLE[m]
                ns = sorted(int(n) for n in cell)
                mu = np.array([cell[str(n)]["mean"] for n in ns])
                sd = np.array([cell[str(n)]["std"] for n in ns])
                ax.plot(ns, mu, color=col, marker=mk, ls=ls, lw=1.5, ms=4, label=label)
                ax.fill_between(ns, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
                if extend_to and ns[-1] < extend_to:
                    ax.plot([ns[-1], extend_to], [mu[-1], mu[-1]], color=col, ls=":", lw=1.0)
            if S["teacher"] is not None:
                ax.axhline(S["teacher"], color="grey", ls="--", lw=1.0, label=f"Teacher ({S['teacher']:.2f})")
            ax.set_xscale("log", base=2)
            xt = sorted(set(all_n) | ({extend_to} if extend_to and all_n and all_n[-1] < extend_to else set()))
            ax.set_xticks(xt)
            ax.set_xticklabels([f"{n // 1024}k" if n >= 1024 else str(n) for n in xt])
            ax.minorticks_off()
            ax.set_xlabel("calibration images N")
            ax.set_title(BUDGET_LABEL.get(S["budget_metric"], "{t:g}").format(t=t))
        axes[0][0].set_ylabel("top-1 accuracy (%)")
        h, l = axes[0][0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=len(l), bbox_to_anchor=(0.5, -0.02))
        title = f"{DISPLAY.get(S['model'], S['model'])} / {DISPLAY.get(S['dataset'], S['dataset'])}"
        nseeds = max((len(c["seeds"]) for m in S["methods"].values() for tt in m.values() for c in tt.values()), default=0)
        fig.suptitle(f"{title}: accuracy vs calibration-set size (mean $\\pm$ std, {nseeds} seed(s))", y=1.0)
        fig.tight_layout(rect=(0, 0.08, 1, 0.97))
        base = os.path.join(out_dir, f"calibsize_{S['model']}_{S['dataset']}")
        for ext in ("pdf", "png"):
            fig.savefig(f"{base}.{ext}", bbox_inches="tight")
            made.append(f"{base}.{ext}")
        plt.close(fig)
    return made


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roots", nargs="+", default=["results"])
    p.add_argument("--out", default=os.path.join("results", "aggregate", "calibsize"))
    p.add_argument("--extend_to", type=int, default=8192,
                   help="dotted continuation of saturated families up to this N (0 = off)")
    a = p.parse_args(argv)
    S = summarize(load(a.roots))
    os.makedirs(a.out, exist_ok=True)
    json.dump(S, open(os.path.join(a.out, "calibsize_summary.json"), "w"), indent=1)
    made = plot(S, a.out, a.extend_to or None)
    print(f"{len(S)} model(s); wrote {len(made)} files to {a.out}")
    return S, made


if __name__ == "__main__":
    main()
