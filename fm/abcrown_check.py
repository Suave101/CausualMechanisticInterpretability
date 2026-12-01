"""alpha-beta-CROWN (complete verifier, BaB) on Top-1 properties left undecided by CROWN/alpha-CROWN in fm.run_pilot.

Network: JointNet x -> [f_T(x), f_S(x)] as one block-diagonal MLP (fm.nets.stacked_mlp) exported to ONNX. Spec (VNNLIB, unsafe region):
  exists x in B, j != c:  Y_j >= Y_c  (teacher leaves c)   or   Y_{K+j} >= Y_{K+c}  (student leaves c)
"safe" = both keep the teacher's class c on B (our sound Top-1 criterion), "unsafe" = counterexample.

    python -m fm.abcrown_check --pilot /home/suave101/fm/runs/results/pilot_mlp5_seed0.json \
        --student deepabstract:50 --eps 0.02 --max_props 5 --timeout 60
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.nets import plain_mlp, JointNet, stacked_mlp  # noqa: E402

ABC = "/home/suave101/fm/alpha-beta-CROWN/complete_verifier"


def write_spec(path, x0, c, eps, K, lo=0.0, hi=1.0):
    L = [f"(declare-const X_{i} Real)" for i in range(len(x0))] + [f"(declare-const Y_{j} Real)" for j in range(2 * K)]
    for i, v in enumerate(x0.tolist()):
        L += [f"(assert (>= X_{i} {max(lo, v - eps):.8f}))", f"(assert (<= X_{i} {min(hi, v + eps):.8f}))"]
    ors = [f"(and (>= Y_{o + j} Y_{o + c}))" for o in (0, K) for j in range(K) if j != c]
    L.append("(assert (or " + " ".join(ors) + "))")
    open(path, "w").write("\n".join(L) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", required=True)
    p.add_argument("--student", default="deepabstract:50")
    p.add_argument("--eps", type=float, default=0.02)
    p.add_argument("--max_props", type=int, default=5)
    p.add_argument("--timeout", type=float, default=60)
    p.add_argument("--device", default="cpu")
    p.add_argument("--work", default="/home/suave101/fm/runs/abcrown")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from fm.students import build_students
    from src.utils.DataLoader import get_dataset
    pil = json.load(open(a.pilot))
    m, t = a.student.split(":")
    t = float(t)
    teacher, _, students, _ = build_students(pil["model"], pil["seed"])
    sub, mask = students[(m, t)]
    T, S = plain_mlp(teacher), plain_mlp(sub, mask)
    row = next(r for r in pil["rows"] if r["method"] == m and r["target_pct_units"] == t and abs(r["eps"] - a.eps) < 1e-12)
    _, _, test_loader, *_ = get_dataset("uci_digits", batch_size=256, seed=0)
    Xall = torch.cat([x for x, _ in test_loader])
    with torch.no_grad():
        agr = 100.0 * (S(Xall).argmax(1) == T(Xall).argmax(1)).float().mean().item()
        pred = T(Xall).argmax(1)
    assert abs(agr - row["agreement"]) < 1e-9
    os.makedirs(a.work, exist_ok=True)
    onnx = os.path.join(a.work, f"joint_{m}_{int(t)}.onnx")
    J = stacked_mlp(T, S)
    with torch.no_grad():
        assert (J(Xall) - JointNet(T, S)(Xall)).abs().max() < 1e-4
    torch.onnx.export(J, torch.zeros(1, Xall.shape[1]), onnx, input_names=["input"],
                      output_names=["output"], dynamo=False, opset_version=13)
    cfg = os.path.join(a.work, "fm_base.yaml")  # abcrown requires a config file; CLI flags override it
    open(cfg, "w").write("general:\n  complete_verifier: bab\n"
                         "solver:\n  batch_size: 512\n  alpha-crown:\n    iteration: 50\n  beta-crown:\n    iteration: 20\n")
    pp = row["per_point"]
    und = [i for i in range(len(pp["top1_alpha"])) if not pp["top1_alpha"][i] and not pp["pgd_disagree"][i]]
    res = []
    for i in und[: a.max_props]:
        gi = pil["test_indices"][i]
        spec = os.path.join(a.work, f"top1_{m}_{int(t)}_pt{i}_eps{a.eps}.vnnlib")
        write_spec(spec, Xall[gi], int(pred[gi]), a.eps, T[-1].out_features)
        rfile = os.path.join(a.work, f"res_{m}_{int(t)}_pt{i}.txt")
        t0 = time.time()
        pr = subprocess.run([sys.executable, "abcrown.py", "--config", cfg, "--onnx_path", onnx, "--vnnlib_path", spec, "--device", a.device,
                             "--timeout", str(a.timeout), "--results_file", rfile],
                            cwd=ABC, capture_output=True, text=True)
        dt = time.time() - t0
        txt = open(rfile).read() if os.path.exists(rfile) else ""
        # abcrown prints e.g. "Result: safe" / "Result: unsafe-pgd" / "Result: timeout" at the end of the run
        mres = re.search(r"result:\s*([a-z\-]+)", (pr.stdout[-3000:]).lower()) or re.search(r"^([a-z\-]+)", txt.lower())
        raw = mres.group(1) if mres else "error"
        verdict = {"unsat": "verified", "safe": "verified", "sat": "counterexample", "unsafe": "counterexample",
                   "unsafe-pgd": "counterexample"}.get(raw, raw)  # VNN-COMP: unsat = unsafe region empty
        res.append(dict(point=i, test_index=gi, result=raw, verdict=verdict, wall_s=dt,
                        returncode=pr.returncode, tail=pr.stdout[-600:] + pr.stderr[-600:] if not mres else ""))
        print(json.dumps({k: v for k, v in res[-1].items() if k != "tail"}), flush=True)
    json.dump({"student": a.student, "eps": a.eps, "n_undecided_in_pilot": len(und), "timeout_s": a.timeout,
               "device": a.device, "rows": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
