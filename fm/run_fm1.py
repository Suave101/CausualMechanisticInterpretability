"""FM-1 multi-seed: certified teacher-vs-restructured deviation bounds on UCI-digits MLPs, one teacher seed per call.

    python -m fm.run_fm1 --model mlp5 --seed 0 --out fm/results/fm1/mlp5_seed0.json

Students (same teacher, same 100 regions, same certification code as fm/run_pilot.py):
  ours-seq     Causal + LSQ + budget + sequential LSQ refit (current method; fm/students_seq.py)
  id-seq       ID (pivoted QR) + LSQ + budget + sequential refit (strong control; same suite run)
  ours-old     Causal + LSQ + budget (s=1), the pilot / paper configuration (fm/students.py)
  linna        LiNNA (variance basis, L2 coefficients), as in fm/run_linna.py
  deepabstract DeepAbstract (run_deepabstract_baseline), as in the pilot
Per (student, eps) row: everything fm.run_pilot.run_one reports (IBP/CROWN/alpha-CROWN delta on the difference
graph, PGD lower bound, Top-1 certification, PGD disagreement, timings; soundness asserted) optionally (--telescope)
the telescoped residual bound (fm/telescope.py), with PGD lb <= every bound asserted. Students are cached under --cache so a resumed run certifies the same networks;
finished rows are skipped.
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.nets import plain_mlp, padded_mlp, check_plain, hidden_units  # noqa: E402
from fm.run_pilot import run_one, stats, git_head, TOL  # noqa: E402
from fm.telescope import certify_delta_telescope  # noqa: E402

CONFIG = {"ours-seq": "Causal + LSQ (budget) + seq[all,stream,1e-3,2048,bn none]",
          "id-seq": "ID + LSQ (budget) + seq[all,stream,1e-3,2048,bn none]",
          "ours-old": "Causal + LSQ + budget (s=1)", "linna": "LiNNA (variance, l2)", "deepabstract": "DeepAbstract"}
ORDER = ["ours-seq", "id-seq", "ours-old", "linna", "deepabstract"]


def pad_by_index(T, S, kept):
    """Plain student S whose hidden layer l keeps teacher units kept[l] (row order) -> teacher-width plain net."""
    lt = [m for m in T if isinstance(m, nn.Linear)]
    ls = [m for m in S if isinstance(m, nn.Linear)]
    mods, prev = [], None
    for l, (a, b) in enumerate(zip(lt, ls)):
        out_idx = kept[l] if l < len(lt) - 1 else list(range(a.out_features))
        W = torch.zeros_like(a.weight.data)
        bias = torch.zeros_like(a.bias.data)
        Wb = b.weight.data
        if prev is None:
            W[out_idx] = Wb
        else:
            W[torch.tensor(out_idx)[:, None], torch.tensor(prev)[None, :]] = Wb
        bias[out_idx] = b.bias.data
        lin = nn.Linear(W.shape[1], W.shape[0])
        lin.weight.data, lin.bias.data = W, bias
        mods.append(lin)
        if l < len(lt) - 1:
            mods.append(nn.ReLU())
        prev = out_idx
    return nn.Sequential(*mods).eval()


def build_all(model, seed, targets, cache):
    """-> {(method, target): dict(S=plain, Sp=padded, meta)}; cached as one torch file."""
    path = os.path.join(cache, f"{model}_seed{seed}_students.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    from fm.students import build_students, get_teacher
    from fm.students_seq import build_seq_students
    from src.utils.DataLoader import get_dataset
    teacher, ckpt = get_teacher(model, seed)
    T = plain_mlp(teacher)
    _, _, test_loader, *_ = get_dataset("uci_digits", batch_size=256, seed=0)
    Xall = torch.cat([x for x, _ in test_loader])
    out, times = {}, {}
    t0 = time.time()
    _, _, old, old_json = build_students(model, seed, tuple(targets))
    times["old_suite_s"] = time.time() - t0
    old_rows = {(r["config"], r["target"]): r for r in json.load(open(old_json))["results"]}
    for (m, t), (sub, mask) in old.items():
        name = "ours-old" if m == "ours" else "deepabstract"
        r = old_rows.get((CONFIG[name], t), {})
        S = plain_mlp(sub, mask)
        out[(name, t)] = dict(S=S, Sp=padded_mlp(sub, mask), meta=dict(
            suite_zs_acc=r.get("zs_acc"), suite_zs_agr=r.get("zs_agr"), suite_pct_kept=r.get("pct_kept"),
            plain_vs_masked_err=check_plain(sub, mask, S, Xall)))
    t0 = time.time()
    seq, _ = build_seq_students(model, seed, tuple(targets), sens_from=old_json)
    times["seq_suite_s"] = time.time() - t0
    for (name, t), (sub, mask, r) in seq.items():
        S = plain_mlp(sub, mask)
        out[(name, t)] = dict(S=S, Sp=padded_mlp(sub, mask), meta=dict(
            suite_zs_acc=r["zs_acc"], suite_zs_agr=r["zs_agr"], suite_pct_kept=r["pct_kept"],
            plain_vs_masked_err=check_plain(sub, mask, S, Xall)))
    # LiNNA (CPU), as in fm/run_linna.py
    import copy
    from linna.abstraction import Abstraction
    from linna.network import Network
    train_loader, *_ = get_dataset("uci_digits", batch_size=64, seed=0)
    for t in targets:
        t0 = time.time()
        torch.manual_seed(0)
        ab = Abstraction(network=Network(copy.deepcopy(T)), basis_finder="variance", coef_finder="l2",
                         loader=train_loader)
        ab.determine_bases(1.0 - t / 100.0, random_choice=False)
        ab.abstract_all()
        S = ab.network.torch_model.eval().float()
        kept = [list(ab.network.layers[l].active_neurons) for l in range(len(ab.network.layers) - 1)]
        Sp = pad_by_index(T, S, kept)
        with torch.no_grad():
            err = (Sp(Xall) - S(Xall)).abs().max().item()
        assert err < 1e-4, f"LiNNA padding mismatch {err}"
        out[("linna", t)] = dict(S=S, Sp=Sp, meta=dict(time_build_s=time.time() - t0, padded_err=err))
    for v in out.values():
        with torch.no_grad():
            v["meta"]["padded_vs_plain_err"] = (v["Sp"](Xall) - v["S"](Xall)).abs().max().item()
        assert v["meta"]["padded_vs_plain_err"] < 1e-4
    res = {"students": out, "times": times, "checkpoint": ckpt}
    os.makedirs(cache, exist_ok=True)
    torch.save(res, path)
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="mlp5", choices=["mlp3", "mlp5"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--targets", type=float, nargs="+", default=[70.0, 50.0, 30.0])
    p.add_argument("--eps", type=float, nargs="+", default=[0.01, 0.02])
    p.add_argument("--methods", nargs="+", default=ORDER)
    p.add_argument("--alpha_iters", type=int, default=20)
    p.add_argument("--n_single", type=int, default=2)
    p.add_argument("--telescope", action="store_true", help="also bound the telescoped graph (fm/telescope.py); "
                   "off by default: it reproduces the difference-graph bound, see fm/FM1.md")
    p.add_argument("--gpu_mem_gb", type=float, default=2.8, help="cap on this process's CUDA allocator")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--cache", default="/home/suave101/fm/runs/fm1")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    if a.device == "cuda":
        tot = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_mem_gb / tot))
    import auto_LiRPA
    from fm.students import get_teacher
    from src.utils.DataLoader import get_dataset
    t_start = time.time()
    built = build_all(a.model, a.seed, a.targets, a.cache)
    teacher, ckpt = get_teacher(a.model, a.seed)
    T = plain_mlp(teacher)
    _, _, test_loader, *_ = get_dataset("uci_digits", batch_size=256, seed=0)
    Xall, yall = map(torch.cat, zip(*list(test_loader)))
    with torch.no_grad():
        pred = T(Xall).argmax(1)
    teacher_acc = 100.0 * (pred == yall).float().mean().item()
    idx = torch.nonzero(pred == yall).flatten()[:a.n]
    X, c = Xall[idx], pred[idx]
    if os.path.exists(a.out):
        out = json.load(open(a.out))
        assert out["test_indices"] == idx.tolist() and out["checkpoint"] == ckpt
    else:
        out = {"model": a.model, "seed": a.seed, "checkpoint": ckpt, "teacher_acc": teacher_acc,
               "n_points": len(idx), "test_indices": idx.tolist(), "eps": a.eps, "input_domain": [0.0, 1.0],
               "device": a.device, "rows": [], "build_times": built["times"]}
    out.update(gpu=torch.cuda.get_device_name(0) if a.device == "cuda" else platform.processor(),
               torch=torch.__version__, auto_LiRPA=getattr(auto_LiRPA, "__version__", "?"), repo_commit=git_head(),
               alpha_iters=a.alpha_iters, n_single=a.n_single)
    done = {(r["method"], r["target_pct_units"], r["eps"]) for r in out["rows"]}
    nT = sum(hidden_units(T))
    for m in a.methods:
        for t in a.targets:
            st = built["students"][(m, t)]
            S, Sp = st["S"], st["Sp"]
            with torch.no_grad():
                sp = S(Xall).argmax(1)
            base = dict(method=m, config=CONFIG[m], target_pct_units=t, hidden=hidden_units(S),
                        pct_units_kept=100.0 * sum(hidden_units(S)) / nT,
                        test_acc=100.0 * (sp == yall).float().mean().item(),
                        agreement=100.0 * (sp == pred).float().mean().item(), **st["meta"])
            base["kept_miss_pts"] = base["pct_units_kept"] - t
            for eps in a.eps:
                if (m, t, eps) in done:
                    continue
                t0 = time.time()
                r = run_one(T, S, X, c, eps, a.device, a.n_single, a.alpha_iters)
                r.update(base)
                if a.telescope:
                    lb = torch.tensor(r["per_point"]["pgd_lb"])
                    dal = torch.tensor(r["per_point"]["delta_alpha"])
                    for meth in ("CROWN", "alpha-CROWN"):
                        tr = certify_delta_telescope(T, Sp, X, eps, method=meth, device=a.device,
                                                     alpha_iters=a.alpha_iters)
                        r[f"delta_tele_{meth}"] = stats(tr["delta"])
                        r[f"time_tele_{meth}_batched_per_prop_s"] = tr["time_s"] / len(X)
                        r["per_point"][f"delta_tele_{meth}"] = tr["delta"].tolist()
                        v = int((lb > tr["delta"] + TOL).sum())
                        r["soundness_violations"][f"tele_{meth}"] = v
                        assert v == 0, f"UNSOUND telescoped {meth} bound: {v}"
                    best = torch.minimum(dal, tr["delta"])
                    r["delta_best"] = stats(best)
                    r["per_point"]["delta_best"] = best.tolist()
                    r["tele_better_pct"] = 100.0 * (tr["delta"] < dal).float().mean().item()
                r["n_soundness_checks"] = len(X) * len(r["soundness_violations"]) + len(X)  # + Top-1 check
                r["time_row_s"] = time.time() - t0
                out["rows"].append(r)
                print(f"seed{a.seed} {m:12s} {t:4.0f}% eps={eps:<5} kept={base['pct_units_kept']:5.1f} "
                      f"agr={base['agreement']:5.1f} | alpha med {r['delta_alpha-CROWN']['median']:.3f}"
                      + (f" tele-alpha {r['delta_tele_alpha-CROWN']['median']:.3f} best {r['delta_best']['median']:.3f}"
                         if a.telescope else "")
                      + f" | PGD {r['pgd_lb']['median']:.3f} | top1 {r['top1_cert_pct_any']:5.1f}% "
                      f"dis {r['pgd_disagree_pct']:5.1f}% | {r['time_row_s']:.0f}s", flush=True)
                os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
                tmp = a.out + ".tmp"
                json.dump(out, open(tmp, "w"), indent=1)
                os.replace(tmp, a.out)
    out["time_total_s"] = out.get("time_total_s", 0.0) + time.time() - t_start
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
