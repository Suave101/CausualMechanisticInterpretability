"""
Per-stage wall-clock table of the restructuring pipeline from existing suite.json files (read-only).

    python experiments/timing_table.py --root ../CMI-dev/results --out explore_results/timing_table
        [--groups resnet56_cifar10 tv_resnet50_imagenet deit_b_imagenet]

Sources (all written by experiments/experiment_restructuring_suite.py):
  suite-level  state["timings"]: scores_causal_p<N> (batched causal ablation scoring, from the score cache's
               .time.json, i.e. the run that computed it), fingerprints, act_stats_c<N> (LSQ statistics, also the
               input of act-variance/ThiNet/ID scores), sens_<key> (layer-sensitivity profile, our budget; only in the
               suite that computed it -- later suites reuse it via --sens_from), score_<selector> (baseline selector
               scores beyond the shared statistics), total_eval_teacher.
  per row      timings: budget (allocation incl. any profiling done on first use), select, repair (LSQ fold; in seq
               suites written before the separate "seq" timer it also contains the sequential refit), seq, recal,
               eval.
The sequential refit time of older rows is estimated as repair(seq suite) - repair(matching non-seq suite) on the
same (seed, config, target). For each stage the table gives the median over seeds (and rows) and n.
Times are wall-clock seconds on whatever GPU ran the suite (cluster runs; not normalised across devices).
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

OURS = "Causal + LSQ + budget (s=1)"
SELECTORS = ["l1", "bn", "taylor", "hrank", "chip", "fpgm", "actvar", "actenergy", "id", "thinet", "deepabstract", "dvbp"]
ROW_CONFIGS = [OURS, "L1-norm + LSQ (budget)", "ThiNet + LSQ (budget)", "Act-variance + LSQ (budget)",
               "Taylor-FO + LSQ (budget)", "DVBP score + LSQ (budget)", "L1-norm + LSQ (uniform)"]
SEQ_TOKEN = re.compile(r"_seq[0-9a-z]*")


def med(v):
    v = [x for x in v if x is not None]
    return (float(np.median(v)), len(v)) if v else (None, 0)


def fmt(m, n):
    if m is None:
        return "--"
    s = f"{m:.1f}" if m >= 1 else f"{m:.2f}"
    return f"{s} (n={n})"


def collect(root, group):
    shared = defaultdict(dict)   # stage -> seed -> value
    rows = defaultdict(lambda: defaultdict(list))  # (config, stage) -> seed -> [values]
    rep = {}  # (seed, suite_base, is_seq, config, target) -> repair time
    seqk = defaultdict(lambda: defaultdict(list))  # config -> seed -> [seq times]
    suites = sorted(glob.glob(os.path.join(root, f"{group}_seed*", "*", "suite.json")))
    for p in suites:
        st = json.load(open(p))
        seed = st.get("seed")
        sdir = os.path.basename(os.path.dirname(p))
        sq = st.get("config", {}).get("seq_refit")
        is_seq = bool(sq)
        tag = (f" + seq[{sq[3]}{', head ' + sq[5] if len(sq) > 5 and sq[5] != 'refit' else ''}]") if sq else ""
        base = SEQ_TOKEN.sub("", sdir)
        for k, v in st.get("timings", {}).items():
            if k.startswith("scores_causal_p256"):
                stage = "causal scoring (p256)"
            elif k == "fingerprints":
                stage = "fingerprints"
            elif k.startswith("act_stats_c"):
                stage = f"activation statistics ({k[len('act_stats_'):]})"
            elif re.match(r"sens_lsq_s1\.0_w0\.5_kl_r0\.001_bnfull_p256_c\d+$", k):
                stage = "sensitivity profile (our budget)"
            elif k.startswith("score_"):
                stage = f"selector score: {k[6:]}"
            elif k == "total_eval_teacher":
                stage = "teacher evaluation"
            else:
                continue
            # a stage computed in several suites of a seed (no cache reuse): keep the largest (= the real compute)
            shared[stage][seed] = max(v, shared[stage].get(seed, 0.0))
        for r in st.get("results", []):
            c, t, tm = r["config"], r["target"], r.get("timings", {})
            if c not in ROW_CONFIGS:
                continue
            for stage in ("budget", "select", "repair", "seq", "recal", "eval"):
                if stage in tm:
                    rows[(c + tag, stage)][seed].append(tm[stage])
            rep[(seed, base, tag, c, t)] = tm.get("repair")
            if is_seq and "seq" in tm:
                seqk[c + tag][seed].append(tm["seq"])
    # older seq rows: refit time = repair(seq) - repair(non-seq) of the same row
    for (seed, base, tag, c, t), v in rep.items():
        if not tag or v is None or seqk[c + tag].get(seed):
            continue
        b = rep.get((seed, base, "", c, t))
        if b is not None:
            rows[(c + tag, "seq (est. = repair diff)")][seed].append(max(0.0, v - b))
    return suites, shared, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results")
    ap.add_argument("--out", default="explore_results/timing_table")
    ap.add_argument("--groups", nargs="+", default=["resnet56_cifar10", "tv_resnet50_imagenet", "deit_b_imagenet"])
    a = ap.parse_args()
    md, js = ["# Per-stage wall-clock (seconds; median over seeds, per-row stages: median over seeds of the "
              "per-seed median over targets)", ""], {}
    for g in a.groups:
        suites, shared, rows = collect(a.root, g)
        js[g] = {"n_suites": len(suites), "shared": {}, "rows": {}}
        md += [f"## {g} ({len(suites)} suites)", "", "| one-off stage | s |", "|---|---|"]
        for stage in sorted(shared):
            m, n = med(list(shared[stage].values()))
            js[g]["shared"][stage] = {"median_s": m, "n_seeds": n, "per_seed": shared[stage]}
            md.append(f"| {stage} | {fmt(m, n)} |")
        missing = [f"selector score: {s}" for s in SELECTORS if f"selector score: {s}" not in shared]
        md += ["", f"Missing one-off stages: {', '.join(missing) or 'none'}"
               + (" (score_actvar/l1 are ~0 s: derived from activation statistics / weights)" if shared else ""), "",
               "| per-row stage (per target) | " + " | ".join(["budget", "select", "repair", "seq", "seq (est.)",
                                                              "recal", "eval"]) + " |", "|---" * 8 + "|"]
        for c in sorted({k[0] for k in rows}):
            cells = []
            for stage in ("budget", "select", "repair", "seq", "seq (est. = repair diff)", "recal", "eval"):
                per_seed = [float(np.median(v)) for v in rows.get((c, stage), {}).values() if v]
                m, n = med(per_seed)
                js[g]["rows"].setdefault(c, {})[stage] = {"median_s": m, "n_seeds": n}
                cells.append(fmt(m, n))
            md.append(f"| {c} | " + " | ".join(cells) + " |")
        md.append("")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out + ".md", "w").write("\n".join(md) + "\n")
    json.dump(js, open(a.out + ".json", "w"), indent=1)
    print("\n".join(md))


if __name__ == "__main__":
    main()
