"""FM-1 pilot add-on: LiNNA (Chau, Kretinsky & Mohr, ATVA 2023; https://github.com/cxlvinchau/LiNNA,
Apache-2.0) students on the same teacher/points/eps as fm.run_pilot, certified with the same code.

LiNNA replaces removed neurons by linear combinations of a basis (variance basis, L2 coefficients);
reduction rate r keeps (1 - r) of the units in every layer.

    python -m fm.run_linna --pilot /home/suave101/fm/runs/results/pilot_mlp5_seed0.json \
        --out /home/suave101/fm/runs/results/pilot_mlp5_seed0_linna.json
"""
import argparse
import copy
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fm.nets import plain_mlp, hidden_units  # noqa: E402
from fm.run_pilot import run_one  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", required=True, help="pilot JSON (teacher checkpoint, test indices, eps)")
    p.add_argument("--targets", type=float, nargs="+", default=[90.0, 70.0, 50.0, 30.0])
    p.add_argument("--basis", default="variance", choices=["variance", "greedy"])
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n_single", type=int, default=5)
    p.add_argument("--alpha_iters", type=int, default=20)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from linna.abstraction import Abstraction
    from linna.network import Network
    from fm.students import get_teacher
    from src.utils.DataLoader import get_dataset
    pil = json.load(open(a.pilot))
    teacher, ckpt = get_teacher(pil["model"], pil["seed"])
    assert os.path.abspath(ckpt) == os.path.abspath(pil["checkpoint"])
    T = plain_mlp(teacher)
    train_loader, _, test_loader, *_ = get_dataset("uci_digits", batch_size=64, seed=0)
    Xall, yall = map(torch.cat, zip(*list(test_loader)))
    with torch.no_grad():
        pred = T(Xall).argmax(1)
    idx = torch.tensor(pil["test_indices"])
    X, c = Xall[idx], pred[idx]
    out = {k: pil[k] for k in ("model", "seed", "checkpoint", "teacher_acc", "n_points", "test_indices", "eps")}
    out.update(method=f"LiNNA ({a.basis}, l2)", rows=[], device=a.device)
    for t in a.targets:
        t0 = time.time()
        torch.manual_seed(0)
        ab = Abstraction(network=Network(copy.deepcopy(T)), basis_finder=a.basis, coef_finder="l2", loader=train_loader)
        ab.determine_bases(1.0 - t / 100.0, random_choice=False)
        ab.abstract_all()
        S = ab.network.torch_model.eval().float()
        t_build = time.time() - t0
        with torch.no_grad():
            agr = 100.0 * (S(Xall).argmax(1) == pred).float().mean().item()
            acc = 100.0 * (S(Xall).argmax(1) == yall).float().mean().item()
        base = dict(method="linna", config=out["method"], target_pct_units=t, hidden=hidden_units(S),
                    pct_units_kept=100.0 * sum(hidden_units(S)) / sum(hidden_units(T)), test_acc=acc,
                    agreement=agr, time_build_s=t_build)
        for eps in pil["eps"]:
            r = run_one(T, S, X, c, eps, a.device, a.n_single, a.alpha_iters)
            r.update(base)
            out["rows"].append(r)
            print(f"linna {t:4.0f}% eps={eps:<5} agr={agr:5.1f} | delta alpha med {r['delta_alpha-CROWN']['median']:.3f}"
                  f" | PGD med {r['pgd_lb']['median']:.3f} | top1 cert {r['top1_cert_pct_any']:5.1f}%", flush=True)
            json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
