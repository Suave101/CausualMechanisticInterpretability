"""Aggregate FM-1 multi-seed runs (fm/results/fm1/<model>_seed<N>.json) into mean +- std over teacher seeds.

    python -m fm.aggregate_fm1 --model mlp5 --out_json fm/results/fm1_multiseed.json --out_md fm/results/fm1_table.md

Per seed, each (method, keep, eps) row is first reduced to its median over the 100 regions (as in the pilot);
the table reports mean +- std (ddof=1) of those per-seed values over seeds. Rows whose actual kept fraction misses
the target by more than 2 points are kept in the JSON but flagged and footnoted in the table.
"""
import argparse
import glob
import json
import os

import numpy as np

ORDER = ["ours-seq", "id-seq", "ours-old", "linna", "deepabstract"]
LABEL = {"ours-seq": "**Ours (seq refit)**", "id-seq": "ID + LSQ + budget + seq", "ours-old": "Ours (pilot, no seq)",
         "linna": "LiNNA", "deepabstract": "DeepAbstract"}
METRICS = {"pct_units_kept": lambda r: r["pct_units_kept"], "agreement": lambda r: r["agreement"],
           "test_acc": lambda r: r["test_acc"], "delta_alpha_median": lambda r: r["delta_alpha-CROWN"]["median"],
           "delta_crown_median": lambda r: r["delta_CROWN"]["median"], "pgd_lb_median": lambda r: r["pgd_lb"]["median"],
           "delta_alpha_mean": lambda r: r["delta_alpha-CROWN"]["mean"], "pgd_lb_mean": lambda r: r["pgd_lb"]["mean"],
           "tightness_alpha_over_pgd_median": lambda r: r["tightness_ratio_alpha_over_pgd"]["median"],
           "top1_cert_pct": lambda r: r["top1_cert_pct_any"], "pgd_disagree_pct": lambda r: r["pgd_disagree_pct"],
           "top1_undecided_pct": lambda r: r["top1_undecided_pct"],
           "time_alpha_batched_per_prop_s": lambda r: r["time_delta_alpha-CROWN_batched_per_prop_s"],
           "time_crown_batched_per_prop_s": lambda r: r["time_delta_CROWN_batched_per_prop_s"],
           "time_alpha_single_prop_s": lambda r: r["time_single_prop_s"]["alpha-CROWN"],
           "time_pgd_per_point_s": lambda r: r["time_pgd_per_point_s"], "time_row_s": lambda r: r["time_row_s"]}


def ms(v):
    v = np.asarray(v, dtype=float)
    return dict(mean=float(v.mean()), std=float(v.std(ddof=1)) if len(v) > 1 else 0.0, n=int(len(v)),
                values=[float(x) for x in v])


def fmt(d, nd=3):
    return f"{d['mean']:.{nd}f} ± {d['std']:.{nd}f}"


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="mlp5")
    p.add_argument("--glob", default=None)
    p.add_argument("--lemma_glob", default="fm/results/fm1/lemma_{model}_seed*.json")
    p.add_argument("--verydiff_glob", default="fm/results/fm1/verydiff_{model}_seed*.json")
    p.add_argument("--out_json", default="fm/results/fm1_multiseed.json")
    p.add_argument("--out_md", default="fm/results/fm1_table.md")
    a = p.parse_args(argv)
    files = sorted(glob.glob(a.glob or f"fm/results/fm1/{a.model}_seed*.json"))
    runs = [json.load(open(f)) for f in files]
    seeds = [r["seed"] for r in runs]
    groups, viol, checks, flagged = {}, 0, 0, set()
    for run in runs:
        for r in run["rows"]:
            key = (r["method"], r["target_pct_units"], r["eps"])
            groups.setdefault(key, []).append((run["seed"], r))
            viol += sum(r["soundness_violations"].values()) + r["top1_soundness_violations"]
            checks += run["n_points"] * (len(r["soundness_violations"]) + 1)
            if abs(r["pct_units_kept"] - r["target_pct_units"]) > 2.0:
                flagged.add(key)
    agg = []
    for key in sorted(groups, key=lambda k: (k[2], -k[1], ORDER.index(k[0]))):
        rows = groups[key]
        e = dict(method=key[0], target_pct_units=key[1], eps=key[2], seeds=[s for s, _ in rows],
                 kept_miss_gt_2pts=key in flagged)
        for name, f in METRICS.items():
            e[name] = ms([f(r) for _, r in rows])
        agg.append(e)
    # pooled per-region tightness and time totals
    tot_time = sum(r.get("time_total_s", 0.0) for r in runs)
    out = {"model": a.model, "seeds": seeds, "files": files, "n_points_per_seed": [r["n_points"] for r in runs],
           "teacher_acc": {r["seed"]: r["teacher_acc"] for r in runs},
           "checkpoints": {r["seed"]: r["checkpoint"] for r in runs},
           "repo_commits": sorted({r.get("repo_commit") or "?" for r in runs}),
           "soundness": {"violations": viol, "checks": checks}, "time_total_s": tot_time,
           "rows": agg}
    lem = sorted(glob.glob(a.lemma_glob.format(model=a.model)))
    if lem:
        L = [json.load(open(f)) for f in lem]
        cc, rng = {}, {}
        for d in L:  # per seed: median over layers of the per-layer median ratio
            per = {}
            for c in d["crown_compare"]:
                per.setdefault(c["eps"], []).append(c["ratio_median"])
                rng.setdefault(c["eps"], []).append(c["ratio_median"])
            for k, v in per.items():
                cc.setdefault(k, []).append(float(np.median(v)))
        l1 = max(r["err_L1_full_residual"] for d in L for r in d["rows"] if r["dtype"] == "float64")
        out["lemma"] = {"files": lem, "max_err_L1_float64": l1,
                        "crown_ratio_diffgraph_over_residual": {str(k): dict(ms(v), min=min(rng[k]), max=max(rng[k]))
                                                                 for k, v in sorted(cc.items())}}
    vd = sorted(glob.glob(a.verydiff_glob.format(model=a.model)))
    if vd:
        V = [json.load(open(f)) for f in vd]
        out["verydiff"] = {"files": vd, "consistency_violations": sum(len(d["consistency_violations"]) for d in V),
                           "summary": {os.path.basename(f): d["summary"] for f, d in zip(vd, V)}}
    json.dump(out, open(a.out_json, "w"), indent=1)

    # ---- markdown ---------------------------------------------------------------------------------------------
    n = len(seeds)
    md = [f"# FM-1 multi-seed table: {a.model.upper()} on UCI digits, teacher seeds {seeds} (n = {n})", "",
          f"Values are mean ± std over seeds of each seed's median over {runs[0]['n_points']} regions "
          "(Top-1 / disagreement: % of regions). α = α-CROWN on the difference graph. "
          "kept = actual % of hidden units kept.", "",
          "| keep | ε | method | kept % | test acc % | agr. % | δ α-CROWN | PGD lb | α/PGD | Top-1 cert % | "
          "PGD-disagree % | α ms/prop |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    foot = []
    last = None
    for e in agg:
        k = (e["target_pct_units"], e["eps"])
        mark = ""
        if e["kept_miss_gt_2pts"]:
            mark = f" [^{len(foot) + 1}]"
            foot.append(f"[^{len(foot) + 1}]: {LABEL[e['method']]} at target {e['target_pct_units']:.0f}% keeps "
                        f"{e['pct_units_kept']['mean']:.1f}% of units (misses the target by > 2 points).")
        keep_s = "" if k == last else "%.0f%%" % e["target_pct_units"]
        eps_s = "" if k == last else str(e["eps"])
        md.append(f"| {keep_s} | {eps_s} | "
                  f"{LABEL[e['method']]}{mark} | {e['pct_units_kept']['mean']:.1f} | {fmt(e['test_acc'], 2)} | "
                  f"{fmt(e['agreement'], 2)} | {fmt(e['delta_alpha_median'])} | {fmt(e['pgd_lb_median'])} | "
                  f"{e['tightness_alpha_over_pgd_median']['mean']:.2f} | {fmt(e['top1_cert_pct'], 1)} | "
                  f"{fmt(e['pgd_disagree_pct'], 1)} | {1e3 * e['time_alpha_batched_per_prop_s']['mean']:.0f} |")
        last = k
    da = [e for e in agg if e["method"] == "deepabstract" and e["eps"] == agg[0]["eps"]]
    if da:  # DeepAbstract merges units by clustering, so its kept fraction is not exactly the target
        foot.append("DeepAbstract actual kept % (min–max over seeds): " + ", ".join(
            f"target {e['target_pct_units']:.0f}% → {min(e['pct_units_kept']['values']):.1f}–"
            f"{max(e['pct_units_kept']['values']):.1f}%" for e in da) +
            " (no row misses its target by more than 2 points)." * (not flagged))
    md += ["", *foot, "",
           f"**Soundness:** {viol} violations in {checks:,} checks (PGD lb ≤ IBP / CROWN / α-CROWN δ per region, and "
           "no certified-Top-1 region contains a PGD disagreement)."]
    if "lemma" in out:
        lm = out["lemma"]
        md += ["", f"**Residual lemma (single restructured layer, {len(lm['files'])} seeds):** (L1) max error "
               f"{lm['max_err_L1_float64']:.1e} in float64. Median ratio of CROWN δ, difference graph over "
               "teacher-only residual net, per ε (mean ± std over seeds of the per-seed median over the 5 layers; range over all layers and seeds): " +
               ", ".join(f"ε={k}: {v['mean']:.2f} ± {v['std']:.2f} (range {v['min']:.2f}–{v['max']:.2f})"
                         for k, v in lm["crown_ratio_diffgraph_over_residual"].items()) + "."]
    if "verydiff" in out:
        md += ["", f"**VeryDiff cross-check:** {out['verydiff']['consistency_violations']} consistency violations; "
               "per-file summaries in fm1_multiseed.json."]
    open(a.out_md, "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
