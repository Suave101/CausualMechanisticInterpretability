"""FM-1 pilot: certified teacher-vs-student deviation on UCI digits MLPs.

    python -m fm.run_pilot --model mlp5 --n 100 --eps 0.01 0.02 0.05 --out fm/results/pilot_mlp5_seed0.json

For each student (ours = "Causal + LSQ + budget (s=1)", DeepAbstract) x keep level x eps, over the first
N test points the teacher classifies correctly:
  delta_{IBP,CROWN,alpha-CROWN}: sound upper bounds on sup_B ||f_T - f_S||_inf (difference graph)
  pgd_lb:                        PGD lower bound on the same sup;  soundness: pgd_lb <= every upper bound
  top1_{CROWN,alpha}:            certified Top-1 equivalence (both nets keep the teacher's class on B)
  pgd_disagree:                  a point with different Top-1 predictions was found (=> cannot be certified)
Times: batched bound time / N (amortised) and single-property time on the first few points.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.nets import plain_mlp, check_plain, hidden_units  # noqa: E402
from fm.certify import certify_delta, certify_top1, pgd_delta, pgd_disagree  # noqa: E402

TOL = 1e-4  # float32 slack for the soundness assertions


def stats(v):
    v = np.asarray(v, dtype=float)
    return dict(mean=float(v.mean()), median=float(np.median(v)), p90=float(np.percentile(v, 90)),
                max=float(v.max()))


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(__file__), text=True).strip()
    except Exception:
        return None


def run_one(T, S, X, c, eps, device, n_single, alpha_iters):
    N = len(X)
    row = {"eps": eps}
    deltas = {}
    for m in ("IBP", "CROWN", "alpha-CROWN"):
        r = certify_delta(T, S, X, eps, method=m, device=device, alpha_iters=alpha_iters)
        deltas[m] = r["delta"]
        row[f"delta_{m}"] = stats(r["delta"])
        row[f"time_delta_{m}_batched_per_prop_s"] = r["time_s"] / N
    t = time.time()
    pg = pgd_delta(T, S, X, eps, device=device)
    row["time_pgd_per_point_s"] = (time.time() - t) / N
    lb = pg["delta_lb"]
    row["pgd_lb"] = stats(lb)
    best = torch.minimum(deltas["CROWN"], deltas["alpha-CROWN"])
    row["tightness_ratio_alpha_over_pgd"] = stats((deltas["alpha-CROWN"] / lb.clamp_min(1e-12)).numpy())
    viol = {m: int((lb > d + TOL).sum()) for m, d in deltas.items()}
    row["soundness_violations"] = viol
    assert all(v == 0 for v in viol.values()), f"UNSOUND: PGD lower bound exceeds a certified upper bound: {viol}"
    # Top-1 equivalence
    top = {}
    for m in ("CROWN", "alpha-CROWN"):
        r = certify_top1(T, S, X, c, eps, method=m, device=device, alpha_iters=alpha_iters)
        top[m] = r["certified"]
        row[f"top1_cert_pct_{m}"] = 100.0 * r["certified"].float().mean().item()
        row[f"time_top1_{m}_batched_per_prop_s"] = r["time_s"] / N
    dis = pgd_disagree(T, S, X, c, eps, device=device)
    row["pgd_disagree_pct"] = 100.0 * dis.float().mean().item()
    cert_any = top["CROWN"] | top["alpha-CROWN"]
    row["top1_cert_pct_any"] = 100.0 * cert_any.float().mean().item()
    bad = int((cert_any & dis).sum())
    row["top1_soundness_violations"] = bad
    assert bad == 0, "UNSOUND: a certified Top-1-equivalent region contains a disagreement"
    row["top1_undecided_pct"] = 100.0 * (~cert_any & ~dis).float().mean().item()
    # single-property wall-clock (includes BoundedModule construction)
    single = {"CROWN": [], "alpha-CROWN": []}
    for i in range(min(n_single, N)):
        for m in single:
            t = time.time()
            certify_delta(T, S, X[i:i + 1], eps, method=m, device=device, alpha_iters=alpha_iters)
            single[m].append(time.time() - t)
    row["time_single_prop_s"] = {m: float(np.median(v)) for m, v in single.items()}
    row["per_point"] = {"delta_CROWN": deltas["CROWN"].tolist(), "delta_alpha": deltas["alpha-CROWN"].tolist(),
                        "pgd_lb": lb.tolist(), "top1_alpha": top["alpha-CROWN"].tolist(), "pgd_disagree": dis.tolist()}
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="mlp5", choices=["mlp3", "mlp5"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--targets", type=float, nargs="+", default=[90.0, 70.0, 50.0, 30.0])
    p.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.02, 0.05])
    p.add_argument("--alpha_iters", type=int, default=20)
    p.add_argument("--n_single", type=int, default=5)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="fm/results/pilot_mlp5_seed0.json")
    a = p.parse_args(argv)

    from fm.students import build_students
    from src.utils.DataLoader import get_dataset
    import auto_LiRPA
    t0 = time.time()
    teacher, ckpt, students, suite_json = build_students(a.model, a.seed, tuple(a.targets))
    t_build = time.time() - t0
    _, _, test_loader, *_ = get_dataset("uci_digits", batch_size=256, seed=0)
    Xall, yall = map(torch.cat, zip(*list(test_loader)))
    T = plain_mlp(teacher)
    check_plain(teacher, None, T, Xall)
    with torch.no_grad():
        pred = T(Xall).argmax(1)
    idx = torch.nonzero(pred == yall).flatten()[:a.n]
    X, c = Xall[idx], pred[idx]
    suite = json.load(open(suite_json))
    acc = {(r["config"], r["target"]): r for r in suite["results"]}
    out = {"model": a.model, "seed": a.seed, "checkpoint": ckpt, "teacher_acc": suite["teacher_acc"],
           "n_points": len(idx), "test_indices": idx.tolist(), "eps": a.eps, "input_domain": [0.0, 1.0],
           "device": a.device, "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else platform.processor(),
           "torch": torch.__version__, "auto_LiRPA": getattr(auto_LiRPA, "__version__", "?"),
           "repo_commit": git_head(), "suite_json": suite_json, "time_build_students_s": t_build,
           "alpha_iters": a.alpha_iters, "rows": []}
    for (method, target), (sub, mask) in sorted(students.items(), key=lambda kv: (kv[0][0], -kv[0][1])):
        S = plain_mlp(sub, mask)
        err = check_plain(sub, mask, S, Xall)
        with torch.no_grad():
            agr = 100.0 * (S(Xall).argmax(1) == pred).float().mean().item()
            sacc = 100.0 * (S(Xall).argmax(1) == yall).float().mean().item()
        cfg = "Causal + LSQ + budget (s=1)" if method == "ours" else "DeepAbstract"
        srow = acc.get((cfg, target), {})
        base = dict(method=method, config=cfg, target_pct_units=target, hidden=hidden_units(S),
                    pct_units_kept=100.0 * sum(hidden_units(S)) / sum(hidden_units(T)),
                    test_acc=sacc, agreement=agr, suite_zs_acc=srow.get("zs_acc"), suite_zs_agr=srow.get("zs_agr"),
                    plain_vs_masked_err=err)
        for eps in a.eps:
            r = run_one(T, S, X, c, eps, a.device, a.n_single, a.alpha_iters)
            r.update(base)
            out["rows"].append(r)
            print(f"{method:12s} {target:4.0f}% eps={eps:<5} agr={agr:5.1f} | delta CROWN med "
                  f"{r['delta_CROWN']['median']:.3f} alpha med {r['delta_alpha-CROWN']['median']:.3f} | PGD med "
                  f"{r['pgd_lb']['median']:.3f} | top1 cert {r['top1_cert_pct_any']:5.1f}% PGD-disagree "
                  f"{r['pgd_disagree_pct']:5.1f}% | alpha {r['time_delta_alpha-CROWN_batched_per_prop_s']*1e3:.1f} ms/prop",
                  flush=True)
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            json.dump(out, open(a.out, "w"), indent=1)
    # context: teacher alone certified robust (the Top-1 criterion needs it)
    from fm.certify import _bounded, _region
    out["teacher_robust_pct"] = {}
    K = T[-1].out_features
    for eps in a.eps:
        C = torch.zeros(len(c), K - 1, K)
        for b, cb in enumerate(c.tolist()):
            others = [j for j in range(K) if j != cb]
            C[b, range(K - 1), cb] = 1.0
            C[b, range(K - 1), others] = -1.0
        bm = _bounded(T.to(a.device), X.to(a.device), a.device)
        lb, _ = bm.compute_bounds(x=(_region(X.to(a.device), eps, 0.0, 1.0),), C=C.to(a.device),
                                  method="alpha-CROWN", bound_upper=False)
        out["teacher_robust_pct"][str(eps)] = 100.0 * (lb.min(1).values > 0).float().mean().item()
    out["time_total_s"] = time.time() - t0
    json.dump(out, open(a.out, "w"), indent=1)
    print("teacher certified robust %:", out["teacher_robust_pct"])


if __name__ == "__main__":
    main()
