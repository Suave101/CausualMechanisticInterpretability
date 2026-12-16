"""
Aggregates every suite.json under --roots into publication tables, statistics and plots.

    python experiments/aggregate_results.py                       # results/ -> results/aggregate/
    python experiments/aggregate_results.py --roots results /path/to/hpc/results --out results/aggregate

Groups rows by (model, dataset, budget metric, config, target) and reports mean +- std and n over teacher
seeds (ImageNet: calibration seeds). A config that appears in several suites of the same run (e.g. the
main and baselines suites) is counted once per seed.

Rows produced with the sequential LSQ refit (--seq_refit != none; the row carries "seq_refit") are renamed so they
never merge with the paper rows: "<config> + seq" for the recommended setting (all, stream, ridge 1e-3, 2048
samples, bn none), otherwise "abl:seq[<differing settings>] <config>" (reported with the ablations).

Rows produced with the budget profile-conditioning fix (suite config "budget_fix" = [floor, min_keep], from
--budget_floor/--budget_min_keep; fallback: out_dir suffix _fixA/_fixB/_fixC) get a suffix so they never merge with
the original rows: "<config> [floor+min0.3]", "[floor]", "[floor+min0.3, DP]" (suite allocator dp). Only rows
whose allocation the fix changes (budget "sens") are renamed; uniform/global rows keep their names. They are
variants of our method and are left out of the paired-test family (the tests of the other rows are unchanged).
Rows of runs with the unified sensitivity profiler (suite config "profile_ref" = "bnrecal", --profile_ref) get
" [profile:bnrecal]" the same way (before any budget-fix tag), e.g. "Causal + LSQ + budget (s=1) + seq [profile:bnrecal]".

Statistics: for every (model, dataset, metric) our configuration (--ours) is compared with every other
config on the pairs (seed, target) where both exist: paired t-test and Wilcoxon signed-rank on the
accuracy differences, Holm-corrected over the configs compared within the group (scipy.stats).

Outputs in --out: tables.md, tables.tex (booktabs), summary.json, and plots
acc_vs_flops_<model>_<dataset>.png, acc_vs_units_<model>_<dataset>.png, selection_<model>_<dataset>.png.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

OURS = "Causal + LSQ + budget (s=1)"
SUITE_PRIORITY = {"main": 0, "baselines": 1, "ablations": 2, "finetune": 3}
DISPLAY = {"resnet18": "ResNet-18", "resnet50": "ResNet-50", "resnet56": "ResNet-56", "vgg16": "VGG-16-BN",
           "mlp3": "MLP-3", "mlp5": "MLP-5", "tv_resnet18": "ResNet-18", "tv_resnet50": "ResNet-50",
           "cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "uci_digits": "UCI digits", "imagenet": "ImageNet"}


SEQ_DEFAULT = {"scope": "all", "target": "stream", "ridge": 1e-3, "samples": 2048, "bn": "none", "head": "refit",
               "clsw": 1.0, "sw": "div", "hridge": None}  # head / clsw / sw / hridge: recorded only when not default


def seq_config_name(config, seq):
    """Display name of a row produced with the sequential refit;
    seq = [scope, target, ridge, samples, bn(, head, clsw(, stream weight, head ridge))]."""
    if not seq:
        return config
    vals = dict(zip(("scope", "target", "ridge", "samples", "bn", "head", "clsw", "sw", "hridge"), seq))
    diff = [f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}" for k, v in vals.items() if SEQ_DEFAULT[k] != v]
    if not diff:
        return f"{config} + seq"
    base = config[4:] if config.startswith("abl:") else config
    return f"abl:seq[{','.join(diff)}] {base}"


# out_dir suffix -> budget_fix (fallback for suite.json files written before run_config["budget_fix"] existed)
FIX_SUFFIX = {"fixA": (["auto", 0.3], "greedy"), "fixB": (["auto", 0.0], "greedy"), "fixC": (["auto", 0.3], "dp")}


def budget_fix_of(st, path=""):
    """(floor, min_keep, allocator) of a suite run with the budget fix, else None."""
    cfg = st.get("config", {})
    bf, alloc = cfg.get("budget_fix"), cfg.get("allocator", "greedy")
    if not bf:
        d = os.path.basename(os.path.dirname(os.path.abspath(path))) if path else ""
        for sfx, (fx, al) in FIX_SUFFIX.items():
            if d.endswith("_" + sfx):
                bf, alloc = fx, ("dp" if "dp" in (al, alloc) else alloc)  # the suffix names the allocator
                break
    if not bf:
        return None
    floor, mink = bf
    if (floor in (None, "none")) and not mink:
        return None
    return floor, float(mink or 0.0), alloc


def budget_fix_tag(fix):
    """(floor, min_keep, allocator) -> ' [floor+min0.3, DP]' etc."""
    floor, mink, alloc = fix
    parts = []
    if floor not in (None, "none"):
        parts.append("floor" if floor == "auto" else f"floor={float(floor):g}")
    if mink:
        parts.append(f"min{mink:g}")
    tag = "+".join(parts)
    if alloc and alloc != "greedy":
        tag += f", {alloc.upper()}"
    return f" [{tag}]"


def profile_ref_tag(st):
    """' [profile:bnrecal]' for runs with the unified profiler (suite config profile_ref), else ''.
    explore_results/REVIEW_FIX_PROFILER.md"""
    cfg = st.get("config", {})
    ref = cfg.get("profile_ref")
    if not ref or ref == "teacher":
        return ""
    recal = cfg.get("profile_recal")  # [eval|train, n images] (--profile_recal_data/_images), absent = default
    return f" [profile:{ref}" + (f" recal:{recal[0]}{recal[1]}" if recal else "") + "]"


def calib_total_tag(st):
    """' [calib:N]' for --calib_total runs (calibration-size sweep, explore_results/CALIBSIZE_PLAN.md), else ''.
    Applied to every row (also uniform/global ones), so sweep rows never merge with the paper's rows."""
    ct = st.get("config", {}).get("calib_total")
    return f" [calib:{ct['n']}]" if ct else ""


def is_fix_variant(cfg):
    return " [floor" in cfg or " [min" in cfg or " [profile:" in cfg or " [calib:" in cfg


def load_states(roots, include_smoke=False):
    states = []
    for root in roots:
        for p in sorted(glob.glob(os.path.join(root, "**", "suite.json"), recursive=True)):
            if os.sep + "aggregate" + os.sep in p:
                continue
            try:
                st = json.load(open(p))
            except (OSError, json.JSONDecodeError) as e:
                print(f"skipping {p}: {e}")
                continue
            if st.get("config", {}).get("smoke") and not include_smoke:
                continue
            st["_path"] = p
            fix = budget_fix_of(st, p)
            pref = profile_ref_tag(st)
            ctag = calib_total_tag(st)
            for r in st.get("results", []):
                if r.get("seq_refit") and not r.get("_seq_named"):
                    r["config"] = seq_config_name(r["config"], r["seq_refit"])
                    r["_seq_named"] = True
                if pref and r.get("budget") == "sens" and not r.get("_pref_named"):
                    r["config"] += pref
                    r["_pref_named"] = True
                if fix and r.get("budget") == "sens" and not r.get("_fix_named"):
                    r["budget_fix"] = [fix[0], fix[1], fix[2]]
                    r["config"] += budget_fix_tag(fix)
                    r["_fix_named"] = True
                if ctag and not r.get("_calib_named"):
                    r["config"] += ctag
                    r["_calib_named"] = True
            st.setdefault("suite", "main")
            st.setdefault("budget_metric", "units")
            st.setdefault("dataset", "cifar10")
            states.append(st)
    return states


def collect(states, metric_key="zs_acc"):
    """{(model, dataset, budget_metric): {config: {target: {seed: row}}}} (first suite wins per seed)."""
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for st in sorted(states, key=lambda s: SUITE_PRIORITY.get(s["suite"], 9)):
        g = (st["model"], st["dataset"], st["budget_metric"])
        for r in st["results"]:
            if metric_key not in r:
                continue
            cell = out[g][r["config"]][r["target"]]
            if st["seed"] not in cell:
                cell[st["seed"]] = dict(r, _suite=st["suite"], _teacher=st["teacher_acc"])
    return out


def mstd(v):
    v = np.asarray(v, dtype=float)
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else 0.0), int(len(v))


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def paired_tests(ours, other):
    """ours/other: {target: {seed: value}} -> stats over matching (seed, target) pairs."""
    from scipy import stats
    d = [ours[t][s] - other[t][s] for t in ours if t in other for s in ours[t] if s in other[t]]
    d = np.asarray(d, dtype=float)
    res = {"n_pairs": int(len(d)), "mean_diff": float(d.mean()) if len(d) else float("nan")}
    if len(d) >= 2 and np.any(d != 0):
        res["t_p"] = float(stats.ttest_rel(d, np.zeros_like(d)).pvalue) if np.std(d) > 0 else (0.0 if d.mean() != 0 else 1.0)
        res["wilcoxon_p"] = float(stats.wilcoxon(d).pvalue)
    else:
        res["t_p"] = res["wilcoxon_p"] = 1.0 if len(d) else float("nan")
    return res


def values(cfg_cells, key="zs_acc"):
    return {t: {s: r[key] for s, r in seeds.items() if key in r} for t, seeds in cfg_cells.items()}


def build_summary(states, ours=OURS):
    acc = collect(states)
    summary = {"groups": {}}
    for (model, ds, metric), cfgs in acc.items():
        gkey = f"{model}|{ds}|{metric}"
        G = {"model": model, "dataset": ds, "budget_metric": metric, "configs": {}, "tests": {}}
        for cfg, cells in cfgs.items():
            C = {}
            for t, seeds in sorted(cells.items()):
                rows = list(seeds.values())
                C[str(t)] = {k: mstd([r[k] for r in rows if k in r]) for k in
                             ("zs_acc", "zs_agr", "flops_pct", "params_pct", "pct_kept", "ft_acc") if any(k in r for r in rows)}
                C[str(t)]["sliced"] = all(r.get("sliced", False) for r in rows)
                C[str(t)]["seeds"] = sorted(seeds)
            G["configs"][cfg] = C
        ours_name = ours if ours in cfgs else None
        if ours_name:
            ov = values(cfgs[ours_name])
            names, tests = [], []
            for cfg, cells in cfgs.items():
                if cfg == ours_name or cfg.startswith("abl:") or is_fix_variant(cfg):
                    continue  # budget-fix rows are variants of ours: kept out of the Holm family
                tst = paired_tests(ov, values(cells))
                if tst["n_pairs"] >= 2:
                    names.append(cfg)
                    tests.append(tst)
            for key in ("t_p", "wilcoxon_p"):
                adj = holm([t[key] for t in tests]) if tests else []
                for t, a in zip(tests, adj):
                    t[key + "_holm"] = a
            G["tests"] = dict(zip(names, tests))
            G["ours"] = ours_name
        # finetune rows: zero-shot and fine-tuned accuracy
        summary["groups"][gkey] = G
    summary["teacher"] = {}
    for st in states:
        summary["teacher"].setdefault(f"{st['model']}|{st['dataset']}", {})[str(st["seed"])] = st["teacher_acc"]
    summary["timings"] = cost_table(states)
    return summary


def cost_table(states):
    """Mean wall-clock seconds per (model, dataset): one-off ingredients and per-row stages per method."""
    out = defaultdict(lambda: defaultdict(list))
    for st in states:
        g = f"{st['model']}|{st['dataset']}"
        for k, v in st.get("timings", {}).items():
            if v is not None and not k.startswith("total_"):
                kk = k.split("_p")[0] if k.startswith("scores_causal") else k
                kk = "sensitivity_profile" if kk.startswith("sens_") else kk
                out[g][kk].append(v)
        for r in st["results"]:
            for stage, v in r.get("timings", {}).items():
                out[g][f"{r.get('method', r['config'])}{'+seq' if r.get('seq_refit') else ''}:{stage}"].append(v)
    return {g: {k: mstd(v) for k, v in d.items()} for g, d in out.items()}


def fmt(m, s, n, digits=1):
    return f"{m:.{digits}f} ± {s:.{digits}f}" if n > 1 else f"{m:.{digits}f}"


def write_tables(summary, out_dir):
    md, tex = ["# Aggregated results", ""], []
    for gkey, G in sorted(summary["groups"].items()):
        model, ds, metric = G["model"], G["dataset"], G["budget_metric"]
        cfgs = [c for c in G["configs"] if not c.startswith("abl:")]
        abls = [c for c in G["configs"] if c.startswith("abl:")]
        targets = sorted({float(t) for c in G["configs"].values() for t in c})
        unit = "FLOPs reduction (%)" if metric == "flops" else "units kept (%)"
        title = f"{DISPLAY.get(model, model)} / {DISPLAY.get(ds, ds)} — {unit}"
        tex_title = title.replace("%", r"\%").replace("—", "--")
        md += [f"## {title}", "", "Zero-shot accuracy mean ± std (n seeds); FLOPs kept % in brackets. "
               "p: paired Wilcoxon vs ours, Holm-corrected.", "",
               "| Config | " + " | ".join(f"{t:g}" for t in targets) + " | n | p (Holm) |",
               "|---|" + "---|" * (len(targets) + 2)]
        tex += [r"\begin{table}[t]", r"\centering", r"\small",
                rf"\caption{{{tex_title}: zero-shot top-1 accuracy (\%), mean $\pm$ std over seeds.}}",
                r"\begin{tabular}{l" + "c" * len(targets) + "c}", r"\toprule",
                "Method & " + " & ".join(f"{t:g}" for t in targets) + r" & $p_{\mathrm{Holm}}$ \\", r"\midrule"]
        best = {}
        for t in targets:
            vals = [G["configs"][c][str(t)]["zs_acc"][0] for c in cfgs if str(t) in G["configs"][c] and "zs_acc" in G["configs"][c][str(t)]]
            best[t] = max(vals) if vals else None
        for c in cfgs:
            cells_md, cells_tex, ns = [], [], []
            for t in targets:
                e = G["configs"][c].get(str(t))
                if not e or "zs_acc" not in e:
                    cells_md.append("")
                    cells_tex.append("--")
                    continue
                m, s, n = e["zs_acc"]
                ns.append(n)
                fl = e.get("flops_pct", (float("nan"),))[0]
                cell = fmt(m, s, n) + (f" [{fl:.0f}]" if metric == "flops" or not np.isnan(fl) else "")
                if "ft_acc" in e:
                    cell += f" → ft {fmt(*e['ft_acc'])}"
                cells_md.append(cell)
                tcell = f"{m:.1f}" + (rf"\,$\pm$\,{s:.1f}" if n > 1 else "")
                if best[t] is not None and abs(m - best[t]) < 1e-9:
                    tcell = r"\textbf{" + tcell + "}"
                cells_tex.append(tcell)
            tst = G.get("tests", {}).get(c)
            p = f"{tst['wilcoxon_p_holm']:.3g}" if tst and "wilcoxon_p_holm" in tst else ("ours" if c == G.get("ours") else "")
            md.append(f"| {c} | " + " | ".join(cells_md) + f" | {max(ns) if ns else 0} | {p} |")
            tex.append(c.replace("&", r"\&").replace("%", r"\%").replace("|", r"$|$") + " & " + " & ".join(cells_tex)
                       + f" & {p} " + r"\\")
        tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
        if abls:
            md += ["", f"### Ablations ({title})", "", "| Ablation | " + " | ".join(f"{t:g}" for t in targets) + " |",
                   "|---|" + "---|" * len(targets)]
            for c in abls:
                md.append(f"| {c[4:]} | " + " | ".join(fmt(*G["configs"][c][str(t)]["zs_acc"]) if str(t) in G["configs"][c] else ""
                                                       for t in targets) + " |")
        if G.get("tests"):
            md += ["", f"Paired tests vs **{G['ours']}** (pairs = seeds × targets):", "",
                   "| Config | pairs | mean Δacc | t p | t p (Holm) | Wilcoxon p | Wilcoxon p (Holm) |", "|---|---|---|---|---|---|---|"]
            for c, t in G["tests"].items():
                md.append(f"| {c} | {t['n_pairs']} | {t['mean_diff']:+.2f} | {t['t_p']:.3g} | {t.get('t_p_holm', float('nan')):.3g} | "
                          f"{t['wilcoxon_p']:.3g} | {t.get('wilcoxon_p_holm', float('nan')):.3g} |")
        md.append("")
    md += ["## Cost (wall-clock seconds, mean ± std over runs)", ""]
    tex += [r"\begin{table}[t]", r"\centering", r"\small", r"\caption{Wall-clock cost (s).}",
            r"\begin{tabular}{llc}", r"\toprule", r"Model & Stage & Seconds \\", r"\midrule"]
    for g, d in sorted(summary["timings"].items()):
        md += [f"### {g}", "", "| Stage | seconds | n |", "|---|---|---|"]
        for k, (m, s, n) in sorted(d.items()):
            md.append(f"| {k} | {fmt(m, s, n, 2)} | {n} |")
            gname, kname = g.replace("|", " / ").replace("_", r"\_"), k.replace("_", r"\_")
            tex.append(f"{gname} & {kname} & {m:.2f} " + r"\\")
        md.append("")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(os.path.join(out_dir, "tables.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    open(os.path.join(out_dir, "tables.tex"), "w", encoding="utf-8").write(
        "% requires \\usepackage{booktabs}\n" + "\n".join(tex) + "\n")


# Plot style per selection criterion: a distinct colour and marker each; ours is black and thicker.
# Colours avoid the teacher line's grey (#8a8984) and the black of ours.
CRITERION_STYLE = {
    "L1-norm": ("#1f77b4", "s"), "BN-|gamma|": ("#17becf", "v"), "Taylor-FO": ("#2ca02c", "^"),
    "HRank": ("#bcbd22", "<"), "CHIP": ("#d62728", "D"), "FPGM": ("#9467bd", ">"),
    "Act-variance": ("#8c564b", "p"), "Act-energy": ("#e377c2", "h"), "ID (QR)": ("#ff7f0e", "P"),
    "ThiNet": ("#005f73", "X"), "k-means": ("#e6ab02", "*"), "Random": ("#b0b0b0", "x"),
    "Top-score": ("#6b6b6b", "d"),
}
OURS_STYLE = dict(color="black", marker="o", lw=2.6, ms=4.5, zorder=5)
_EXTRA_COLOURS = ["#7f3b08", "#542788", "#1b7837", "#c51b7d"]


def criterion_of(cfg):
    """Criterion name of a config label, e.g. 'L1-norm + LSQ (budget)' -> 'L1-norm'."""
    return cfg.split(" + ")[0]


def style_of(cfg, ours=OURS):
    """(colour, marker, linewidth, markersize, zorder, linestyle, legend label) for a line-plot config."""
    if cfg == ours:
        return OURS_STYLE["color"], OURS_STYLE["marker"], OURS_STYLE["lw"], OURS_STYLE["ms"], OURS_STYLE["zorder"], "-", "Ours"
    if cfg == ours + " + seq":
        return "black", "o", 2.0, 4.0, 4, "--", "Ours + seq. refit"
    crit = criterion_of(cfg)
    if crit in CRITERION_STYLE:
        col, mk = CRITERION_STYLE[crit]
    else:
        col, mk = _EXTRA_COLOURS[sum(map(ord, crit)) % len(_EXTRA_COLOURS)], "o"
    return col, mk, 1.2, 3.5, 2, "-", crit if cfg.endswith(" + LSQ (budget)") else cfg


def plots(summary, out_dir, ours=OURS):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e5e1", "legend.frameon": False, "savefig.dpi": 200})
    made = []
    for gkey, G in summary["groups"].items():
        model, ds, metric = G["model"], G["dataset"], G["budget_metric"]
        name = f"{model}_{ds}"
        teacher = np.mean(list(summary["teacher"].get(f"{model}|{ds}", {0: np.nan}).values()))

        def curve(cfg, xkey):
            C = G["configs"][cfg]
            pts = sorted((C[t][xkey][0], C[t]["zs_acc"][0], C[t]["zs_acc"][1]) for t in C if xkey in C[t] and "zs_acc" in C[t])
            return np.array(pts).T if pts else None

        main = [c for c in G["configs"] if not c.startswith("abl:") and "+ mask" not in c and "KD" not in c]
        lsq_budget = [c for c in main if c.endswith("(budget)") and "LSQ" in c]
        if ours in G["configs"]:
            # top-score selection with our budget and LSQ *is* our method: plot it once, as ours
            lsq_budget = [c for c in lsq_budget if criterion_of(c) != "Top-score"]
        sel = [ours] + lsq_budget if lsq_budget else main
        if ours + " + seq" in G["configs"] and ours + " + seq" not in sel:
            sel = [ours, ours + " + seq"] + [c for c in sel if c != ours]
        xkey, xl = ("flops_pct", "FLOPs kept (%)") if metric == "flops" else ("pct_kept", "Units kept (%)")
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.axhline(teacher, color="#8a8984", ls="--", lw=1)
        for c in sel:
            if c not in G["configs"]:
                continue
            cv = curve(c, xkey)
            if cv is None:
                continue
            x, y, s = cv
            col, mk, lw, ms, z, ls, lab = style_of(c, ours)
            ax.plot(x, y, color=col, marker=mk, ms=ms, lw=lw, ls=ls, label=lab, zorder=z)
            ax.fill_between(x, y - s, y + s, color=col, alpha=0.12 if c == ours else 0.08, lw=0, zorder=z - 1)
        ax.set_xlabel(xl)
        ax.set_ylabel("Zero-shot top-1 accuracy (%)")
        ax.set_title(f"{DISPLAY.get(model, model)} / {DISPLAY.get(ds, ds)}"
                     + (" (LSQ repair, sensitivity budget)" if lsq_budget else ""))
        ax.legend(fontsize=6, loc="lower right", ncol=2, handlelength=2.2, columnspacing=1.0)
        fig.tight_layout()
        fn = os.path.join(out_dir, f"acc_vs_{'flops' if metric == 'flops' else 'units'}_{name}.png")
        fig.savefig(fn)
        fig.savefig(fn[:-4] + ".pdf")
        plt.close(fig)
        made.append(fn)

        # selection control: every criterion under the same LSQ repair and our budget, with and without repair
        # (once for the paper repair and once for the rows with the sequential refit, suffix " + seq")
        for sfx in ("", " + seq"):
            rep = {c[:-len(" + LSQ (budget)" + sfx)]: c for c in G["configs"] if c.endswith(" + LSQ (budget)" + sfx)}
            if rep:
                targets = sorted({float(t) for c in rep.values() for t in G["configs"][c]})
                fig, axes = plt.subplots(1, len(targets), figsize=(max(4.5, 3.2 * len(targets)), 3.8), squeeze=False)
                for ax, t in zip(axes[0], targets):
                    items = []
                    for meth, c in rep.items():
                        e = G["configs"][c].get(str(t))
                        m_ = G["configs"].get(f"{meth} + mask (budget){sfx}", {}).get(str(t))
                        if e:
                            items.append((meth, e["zs_acc"][0], e["zs_acc"][1], m_["zs_acc"][0] if m_ else np.nan))
                    if ours + sfx in G["configs"] and str(t) in G["configs"][ours + sfx]:
                        # top-score selection with our budget and LSQ *is* our method: show it once, as "Ours"
                        items = [r for r in items if r[0] != "Top-score"]
                        o = G["configs"][ours + sfx][str(t)]["zs_acc"]
                        m_ = G["configs"].get("Top-score + mask (budget)" + sfx, {}).get(str(t))
                        items.append(("Ours", o[0], o[1], m_["zs_acc"][0] if m_ else np.nan))
                    items.sort(key=lambda r: r[1])
                    ys = np.arange(len(items))
                    bar_cols = ["black" if r[0] == "Ours" else CRITERION_STYLE.get(r[0], ("#9db4cf", "o"))[0] for r in items]
                    ax.barh(ys, [r[1] for r in items], xerr=[r[2] for r in items], color=bar_cols, height=0.7,
                            error_kw=dict(ecolor="#444444", lw=0.8), label="LSQ repair")
                    ax.scatter([r[3] for r in items], ys, marker="D", s=18, facecolor="white", edgecolor="black",
                               linewidth=0.8, zorder=3, label="no repair (mask)")
                    ax.set_yticks(ys)
                    ax.set_yticklabels([r[0] for r in items], fontsize=7)
                    for lbl in ax.get_yticklabels():
                        if lbl.get_text() == "Ours":
                            lbl.set_fontweight("bold")
                    ax.set_title(f"{'FLOPs↓' if metric == 'flops' else 'kept'} {t:g}%")
                    ax.set_xlabel("accuracy (%)")
                # neutral proxy handles (bars are coloured per criterion), placed below the panels so no bar is covered
                from matplotlib.lines import Line2D
                from matplotlib.patches import Patch
                handles = [Patch(facecolor="#9a9a9a", label="LSQ repair (bar; ours in black)"),
                           Line2D([], [], ls="none", marker="D", ms=5, mfc="white", mec="black", label="no repair (mask)")]
                fig.legend(handles=handles, fontsize=7, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
                fig.suptitle(f"Selection control, {DISPLAY.get(model, model)} / {DISPLAY.get(ds, ds)}\n"
                             + ("(same LSQ repair, budget and BN recalibration)" if not sfx else "(same budget, LSQ + sequential refit)"), fontsize=9)
                fig.tight_layout(rect=(0, 0.06, 1, 1))
                fn = os.path.join(out_dir, f"selection_{name}_{metric}{'_seq' if sfx else ''}.png")
                fig.savefig(fn)
                fig.savefig(fn[:-4] + ".pdf")
                plt.close(fig)
                made.append(fn)
    return made


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--roots", nargs="+", default=["results"])
    p.add_argument("--out", default=os.path.join("results", "aggregate"))
    p.add_argument("--ours", default=OURS)
    p.add_argument("--include_smoke", action="store_true")
    p.add_argument("--no_plots", action="store_true")
    args = p.parse_args(argv)
    states = load_states(args.roots, include_smoke=args.include_smoke)
    if not states:
        raise SystemExit(f"no suite.json under {args.roots}")
    os.makedirs(args.out, exist_ok=True)
    summary = build_summary(states, ours=args.ours)
    summary["sources"] = [s["_path"] for s in states]
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
    write_tables(summary, args.out)
    made = [] if args.no_plots else plots(summary, args.out, ours=args.ours)
    print(f"{len(states)} suite.json files -> {args.out} ({len(summary['groups'])} groups, {len(made)} plots)")


if __name__ == "__main__":
    main()
