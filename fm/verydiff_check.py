"""Cross-check fm.run_pilot against VeryDiff (Teuber et al., TACAS 2025; differential zonotopes; Gurobi off).

For a few pilot points/students, VeryDiff decides (timeout -> UNKNOWN):
  top-1   : true Top-1 equivalence on B (relational; can certify cases our "both keep class c" check cannot)
  eps@ub  : ||f_T - f_S||_inf <= alpha-CROWN delta      expected SAFE/UNKNOWN; UNSAFE would contradict CROWN
  eps@mid : ... <= (PGD lb + alpha-CROWN delta) / 2     SAFE means VeryDiff is tighter than alpha-CROWN here
  eps@pgd : ... <= 0.99 * PGD lb                        expected UNSAFE/UNKNOWN; SAFE would contradict PGD

    python -m fm.verydiff_check --pilot /home/suave101/fm/runs/results/pilot_mlp5_seed0.json \
        --students ours:50 deepabstract:50 --eps 0.02 --n 10 --timeout 30
Needs: Julia 1.10 + VeryDiff checkout (USE_GUROBI = false), see /home/suave101/fm/INSTALL.md.
"""
import argparse
import json
import os
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.nets import plain_mlp, padded_mlp, check_plain  # noqa: E402

JL = r'''
using VeryDiff
jobs = readlines(ARGS[1])
open(ARGS[2], "w") do io
    for (k, line) in enumerate(jobs)
        a = split(line, "\t")
        t = @elapsed r = VeryDiff.run_cmd(String.(a[2:end]))
        println(io, a[1], "\t", r, "\t", t); flush(io)
        println(stderr, k, "/", length(jobs), " ", a[1], " -> ", r, " ", round(t, digits=2), "s")
    end
end
'''
CODE = {20: "SAFE", 10: "UNSAFE", 0: "UNKNOWN"}


def export_onnx(net, path, d):
    torch.onnx.export(net.cpu().eval(), torch.zeros(1, d), path, input_names=["input"], output_names=["output"],
                      dynamo=False, opset_version=13)


def write_vnnlib(path, x0, eps, K, lo=0.0, hi=1.0):
    lines = [f"(declare-const X_{i} Real)" for i in range(len(x0))] + [f"(declare-const Y_{j} Real)" for j in range(K)]
    for i, v in enumerate(x0.tolist()):
        lines += [f"(assert (>= X_{i} {max(lo, v - eps):.8f}))", f"(assert (<= X_{i} {min(hi, v + eps):.8f}))"]
    open(path, "w").write("\n".join(lines) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", required=True)
    p.add_argument("--students", nargs="+", default=["ours:50", "deepabstract:50"])
    p.add_argument("--eps", type=float, default=0.02)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--timeout", type=int, default=30)
    p.add_argument("--work", default="/home/suave101/fm/runs/verydiff")
    p.add_argument("--verydiff", default="/home/suave101/fm/VeryDiff")
    p.add_argument("--julia", default="/home/suave101/fm/juliaup/bin/julia")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from fm.students import build_students
    from src.utils.DataLoader import get_dataset
    pil = json.load(open(a.pilot))
    targets = sorted({float(s.split(":")[1]) for s in a.students}, reverse=True)
    teacher, ckpt, students, _ = build_students(pil["model"], pil["seed"], tuple(pil.get("targets", [90.0, 70.0, 50.0, 30.0])))
    _, _, test_loader, *_ = get_dataset("uci_digits", batch_size=256, seed=0)
    Xall = torch.cat([x for x, _ in test_loader])
    T = plain_mlp(teacher)
    os.makedirs(a.work, exist_ok=True)
    tpath = os.path.join(a.work, "teacher.onnx")
    export_onnx(T, tpath, Xall.shape[1])
    jobs, meta = [], {}
    for s in a.students:
        m, t = s.split(":")
        t = float(t)
        sub, mask = students[(m, t)]
        S = plain_mlp(sub, mask)
        row = next(r for r in pil["rows"] if r["method"] == m and r["target_pct_units"] == t and abs(r["eps"] - a.eps) < 1e-12)
        with torch.no_grad():  # the rebuilt student must be the one the pilot certified
            agr = 100.0 * (S(Xall).argmax(1) == T(Xall).argmax(1)).float().mean().item()
        assert abs(agr - row["agreement"]) < 1e-9, (s, agr, row["agreement"])
        spath = os.path.join(a.work, f"{m}_{int(t)}.onnx")
        Sp = padded_mlp(sub, mask)  # VeryDiff needs equal widths; zero-padded = same function
        check_plain(sub, mask, Sp, Xall)
        export_onnx(Sp, spath, Xall.shape[1])
        pp = row["per_point"]
        for i in range(min(a.n, len(pil["test_indices"]))):
            x0 = Xall[pil["test_indices"][i]]
            vpath = os.path.join(a.work, f"pt{i}_eps{a.eps}.vnnlib")
            write_vnnlib(vpath, x0, a.eps, T[-1].out_features)
            ub, lb = pp["delta_alpha"][i], pp["pgd_lb"][i]
            base = [tpath, spath, vpath, "--timeout", str(a.timeout)]
            for kind, args in (("top1", ["--top-1"]), ("eps_ub", ["--epsilon", f"{ub:.6f}"]),
                               ("eps_mid", ["--epsilon", f"{(ub + lb) / 2:.6f}"]),
                               ("eps_pgd", ["--epsilon", f"{0.99 * lb:.6f}"])):
                key = f"{m}:{int(t)}:{i}:{kind}"
                jobs.append("\t".join([key] + base + args))
                meta[key] = dict(student=s, point=i, kind=kind, alpha_delta=ub, pgd_lb=lb,
                                 ours_top1_alpha=pp["top1_alpha"][i], pgd_disagree=pp["pgd_disagree"][i])
    jpath, rpath, jlpath = (os.path.join(a.work, f) for f in ("jobs.tsv", "results.tsv", "run.jl"))
    open(jpath, "w").write("\n".join(jobs) + "\n")
    open(jlpath, "w").write(JL)
    env = dict(os.environ, JULIA_DEPOT_PATH="/home/suave101/fm/julia_depot")
    subprocess.run([a.julia, f"--project={a.verydiff}", "-t", "1", jlpath, jpath, rpath], check=True, env=env)
    res = []
    for line in open(rpath):
        k, r, t = line.rstrip("\n").split("\t")
        res.append(dict(meta[k], result=CODE[int(r)], time_s=float(t)))
    viol = [r for r in res if (r["kind"] == "eps_ub" and r["result"] == "UNSAFE") or
            (r["kind"] == "eps_pgd" and r["result"] == "SAFE") or
            (r["kind"] == "top1" and r["result"] == "UNSAFE" and r["ours_top1_alpha"]) or
            (r["kind"] == "top1" and r["result"] == "SAFE" and r["pgd_disagree"])]
    summ = {}
    for r in res:
        d = summ.setdefault(f"{r['student']}|{r['kind']}", {"SAFE": 0, "UNSAFE": 0, "UNKNOWN": 0, "times": []})
        d[r["result"]] += 1
        d["times"].append(r["time_s"])
    for d in summ.values():
        ts = sorted(d.pop("times"))
        d["median_time_s"] = ts[len(ts) // 2]
    json.dump({"pilot": a.pilot, "eps": a.eps, "timeout_s": a.timeout, "summary": summ,
               "consistency_violations": viol, "rows": res}, open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))
    print("consistency violations:", len(viol))


if __name__ == "__main__":
    main()
