"""VeryDiff cross-check of fm.run_fm1 results (same queries as fm/verydiff_check.py, on the cached FM-1 students).

    python -m fm.verydiff_fm1 --run fm/results/fm1/mlp5_seed0.json --eps 0.02 --n 10 --timeout 20 \
        --out fm/results/fm1/verydiff_mlp5_seed0.json

Per (student, region): top1 (true Top-1 equivalence), eps_ub (||f_T - f_S||_inf <= alpha-CROWN delta; UNSAFE would
contradict CROWN), eps_pgd (<= 0.99 PGD lb; SAFE would contradict PGD), and eps_mid ((PGD + alpha)/2; SAFE means
VeryDiff is tighter than alpha-CROWN) for --mid_targets only. CPU only (Julia, Gurobi off).
"""
import argparse
import json
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.nets import plain_mlp  # noqa: E402
from fm.verydiff_check import JL, CODE, export_onnx, write_vnnlib  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--eps", type=float, default=0.02)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--timeout", type=int, default=20)
    p.add_argument("--methods", nargs="+", default=["ours-seq", "id-seq", "ours-old", "linna", "deepabstract"])
    p.add_argument("--targets", type=float, nargs="+", default=[70.0, 50.0, 30.0])
    p.add_argument("--mid_targets", type=float, nargs="+", default=[50.0])
    p.add_argument("--cache", default="/home/suave101/fm/runs/fm1")
    p.add_argument("--work", default=None)
    p.add_argument("--verydiff", default="/home/suave101/fm/VeryDiff")
    p.add_argument("--julia", default="/home/suave101/fm/juliaup/bin/julia")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from fm.students import get_teacher
    from src.utils.DataLoader import get_dataset
    run = json.load(open(a.run))
    built = torch.load(os.path.join(a.cache, f"{run['model']}_seed{run['seed']}_students.pt"), weights_only=False)
    teacher, ckpt = get_teacher(run["model"], run["seed"])
    assert ckpt == run["checkpoint"]
    T = plain_mlp(teacher)
    _, _, test_loader, *_ = get_dataset("uci_digits", batch_size=256, seed=0)
    Xall = torch.cat([x for x, _ in test_loader])
    work = a.work or os.path.join(a.cache, "verydiff", f"{run['model']}_seed{run['seed']}_eps{a.eps}")
    os.makedirs(work, exist_ok=True)
    tpath = os.path.join(work, "teacher.onnx")
    export_onnx(T, tpath, Xall.shape[1])
    jobs, meta = [], {}
    for i in range(min(a.n, run["n_points"])):
        write_vnnlib(os.path.join(work, f"pt{i}.vnnlib"), Xall[run["test_indices"][i]], a.eps, T[-1].out_features)
    for m in a.methods:
        for t in a.targets:
            st = built["students"][(m, t)]
            row = next(r for r in run["rows"] if r["method"] == m and r["target_pct_units"] == t
                       and abs(r["eps"] - a.eps) < 1e-12)
            with torch.no_grad():  # the cached student must be the one run_fm1 certified
                agr = 100.0 * (st["S"](Xall).argmax(1) == T(Xall).argmax(1)).float().mean().item()
            assert abs(agr - row["agreement"]) < 1e-9, (m, t, agr, row["agreement"])
            spath = os.path.join(work, f"{m}_{int(t)}.onnx")
            export_onnx(st["Sp"], spath, Xall.shape[1])  # zero-padded to teacher widths (VeryDiff pairs neurons)
            pp = row["per_point"]
            for i in range(min(a.n, run["n_points"])):
                ub, lb = pp["delta_alpha"][i], pp["pgd_lb"][i]
                base = [tpath, spath, os.path.join(work, f"pt{i}.vnnlib"), "--timeout", str(a.timeout)]
                kinds = [("top1", ["--top-1"]), ("eps_ub", ["--epsilon", f"{ub:.6f}"]),
                         ("eps_pgd", ["--epsilon", f"{0.99 * lb:.6f}"])]
                if t in a.mid_targets:
                    kinds.append(("eps_mid", ["--epsilon", f"{(ub + lb) / 2:.6f}"]))
                for kind, args in kinds:
                    key = f"{m}:{int(t)}:{i}:{kind}"
                    jobs.append("\t".join([key] + base + args))
                    meta[key] = dict(method=m, target=t, point=i, kind=kind, alpha_delta=ub, pgd_lb=lb,
                                     ours_top1_alpha=pp["top1_alpha"][i], pgd_disagree=pp["pgd_disagree"][i])
    jpath, rpath, jlpath = (os.path.join(work, f) for f in ("jobs.tsv", "results.tsv", "run.jl"))
    open(jpath, "w").write("\n".join(jobs) + "\n")
    open(jlpath, "w").write(JL)
    env = dict(os.environ, JULIA_DEPOT_PATH="/home/suave101/fm/julia_depot")
    subprocess.run([a.julia, f"--project={a.verydiff}", "-t", "1", jlpath, jpath, rpath], check=True, env=env)
    res = []
    for line in open(rpath):
        k, r, t = line.rstrip("\n").split("\t")
        res.append(dict(meta[k], result=CODE[int(r)], time_s=float(t)))
    viol = [r for r in res if (r["kind"] == "eps_ub" and r["result"] == "UNSAFE") or
            (r["kind"] == "eps_pgd" and r["result"] == "SAFE" and r["pgd_lb"] > 0) or
            (r["kind"] == "top1" and r["result"] == "UNSAFE" and r["ours_top1_alpha"]) or
            (r["kind"] == "top1" and r["result"] == "SAFE" and r["pgd_disagree"])]
    summ = {}
    for r in res:
        d = summ.setdefault(f"{r['method']}:{int(r['target'])}|{r['kind']}",
                            {"SAFE": 0, "UNSAFE": 0, "UNKNOWN": 0, "times": []})
        d[r["result"]] += 1
        d["times"].append(r["time_s"])
    for d in summ.values():
        ts = sorted(d.pop("times"))
        d["median_time_s"] = ts[len(ts) // 2]
    json.dump({"run": a.run, "seed": run["seed"], "eps": a.eps, "timeout_s": a.timeout, "n": a.n, "summary": summ,
               "consistency_violations": viol, "n_queries": len(res), "rows": res}, open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))
    print("queries:", len(res), "consistency violations:", len(viol))


if __name__ == "__main__":
    main()
