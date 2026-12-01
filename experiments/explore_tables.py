"""Markdown tables (zs acc at each FLOPs-reduction target) from explore_fast.py result files."""
import json
import sys
from collections import OrderedDict

NAMES = OrderedDict([
    ("sel=causal", "Paper (causal + LSQ + budget, BN full)"),
    ("seq=all,tgt=stream,bn=none", "**Seq-LSQ (greedy)**"),
    ("seq=all,tgt=stream,bn=none,alloc=dp", "**Seq-LSQ (dp)**"),
    ("seq=all,tgt=stream,bn=none,budget=uniform", "Top-score uniform + seq"),
    ("seq=all,tgt=stream,bn=none,sel=id", "ID + budget + seq"),
    ("seq=all,tgt=stream,bn=none,sel=random", "Random + budget + seq"),
])


def table(path):
    rows = json.load(open(path))
    teacher = rows[0]["teacher_acc"]
    by = OrderedDict()
    for r in rows:
        r["variant"] = r["variant"] or "sel=causal"
        by.setdefault(r["variant"], {})[int(round(r["target"]))] = r
    out = [f"`{path}` (teacher {teacher:.2f})", "",
           "| variant | 30% | 50% | 70% | FLOPs kept | s/run |", "|---|---|---|---|---|---|"]
    order = [v for v in NAMES if v in by] + [v for v in by if v not in NAMES]
    for v in order:
        c = by[v]
        cells = [f"{c[k]['zs_acc']:.2f}" if k in c else "-" for k in (30, 50, 70)]
        fl = "/".join(f"{c[k]['flops_pct']:.1f}" for k in (30, 50, 70) if k in c)
        t = sum(c[k]["time_s"] for k in c) / len(c)
        out.append(f"| {NAMES.get(v, v)} | " + " | ".join(cells) + f" | {fl} | {t:.0f} |")
    return "\n".join(out)


if __name__ == "__main__":
    print("\n\n".join(table(p) for p in sys.argv[1:]))
