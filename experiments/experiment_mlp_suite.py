"""
MLP experiments on UCI digits (paper Table 1): trains MLP-3 [128,128,64] and MLP-5 [256,256,128,128,64]
teachers (Adam, lr 1e-3, batch 32, --epochs, default 30) for every seed, then runs the restructuring
suite on each teacher with the same configurations and baselines as the CNN experiments.

    python experiments/experiment_mlp_suite.py                       # 2 models x 5 seeds, main suite
    python experiments/experiment_mlp_suite.py --suites main baselines --budget_metric units
    python experiments/experiment_mlp_suite.py --models mlp3 --seeds 0 --smoke --checkpoint_dir /tmp/ck --results_root /tmp/r

Outputs:
  checkpoints/v2/mlp{3,5}_uci_seed<N>.pth (+ .log.json)           teachers (trained only if missing)
  results/mlp{3,5}_uci_seed<N>/suite.json                          main suite, units budget (Table 1 rows,
                                                                   incl. "+ budget" = sqrt fold + sensitivity
                                                                   budget and "Top-score + LSQ (uniform)")
  results/mlp{3,5}_uci_seed<N>/<suite>_<metric>/suite.json         other suites / FLOPs budgets
  <results_root>/mlp_table1.md                                     mean +- std over seeds of the main rows
Every suite resumes from its suite.json, so the script can be re-run after an interruption.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.DataLoader import get_dataset
from src.models.registry import build_model, default_checkpoint
from src.utils.repro import seed_all, set_deterministic
import experiment_restructuring_suite as suite_mod  # noqa: E402  (same directory)

TABLE1 = ["DeepAbstract", "Causal (fold)", "Causal + budget", "Causal + LSQ", "Causal + LSQ + budget (s=0.3)",
          "Causal + LSQ + budget (s=1)", "Top-score + LSQ (uniform)"]


def train_mlp_teacher(model_name, seed, ckpt_path, epochs=30, lr=1e-3, batch_size=32, max_batches=None):
    """Adam, cross-entropy, fixed epoch count; the data order depends only on `seed`."""
    set_deterministic(seed)
    train_loader, _, test_loader, num_classes, in_dim, _ = get_dataset("uci_digits", batch_size=batch_size, seed=seed)
    model = build_model(model_name, num_classes=num_classes, in_dim=in_dim)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.CrossEntropyLoss()
    log = {"model": model_name, "seed": seed, "epochs": epochs, "lr": lr, "batch_size": batch_size, "loss": []}
    t0 = time.time()
    for _ in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for i, (x, y) in enumerate(train_loader):
            if max_batches is not None and i >= max_batches:
                break
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        log["loss"].append(tot / max(1, n))
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in test_loader:
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    log.update(test_acc=100.0 * correct / total, time_s=time.time() - t0)
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    torch.save(model.state_dict(), ckpt_path)
    json.dump(log, open(ckpt_path + ".log.json", "w"), indent=1)
    print(f"--> {model_name} seed {seed}: teacher test acc {log['test_acc']:.2f}% -> {ckpt_path}", flush=True)
    return log


def table1(results_root, models, seeds, smoke=False):
    lines = ["# UCI digits MLPs: zero-shot test accuracy (%), mean +- std over teacher seeds", ""]
    for m in models:
        states = []
        for s in seeds:
            p = os.path.join(results_root, f"{m}_uci_seed{s}" + ("_smoke" if smoke else ""), "suite.json")
            if os.path.exists(p):
                states.append(json.load(open(p)))
        if not states:
            continue
        targets = sorted({r["target"] for st in states for r in st["results"]})
        tacc = [st["teacher_acc"] for st in states]
        lines += [f"## {m} (n={len(states)} seeds, teacher {np.mean(tacc):.1f} +- {np.std(tacc, ddof=1) if len(tacc) > 1 else 0:.1f}%)", "",
                  "| Method | " + " | ".join(f"{t:g}%" for t in targets) + " |", "|---|" + "---|" * len(targets)]
        for cfg in TABLE1:
            cells = []
            for t in targets:
                v = [r["zs_acc"] for st in states for r in st["results"] if r["config"] == cfg and r["target"] == t]
                cells.append(f"{np.mean(v):.1f} +- {np.std(v, ddof=1) if len(v) > 1 else 0:.1f}" if v else "")
            lines.append(f"| {cfg} | " + " | ".join(cells) + " |")
        lines.append("")
    out = os.path.join(results_root, "mlp_table1.md")
    open(out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["mlp3", "mlp5"], choices=["mlp3", "mlp5"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--epochs", type=int, default=30, help="teacher epochs (paper: 30)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--suites", nargs="+", default=["main"], choices=["main", "baselines", "ablations"])
    p.add_argument("--budget_metric", nargs="+", default=["units"], choices=["units", "flops"])
    p.add_argument("--checkpoint_dir", default="checkpoints/v2")
    p.add_argument("--results_root", default="results")
    p.add_argument("--retrain", action="store_true", help="retrain teachers even if the checkpoint exists")
    p.add_argument("--smoke", action="store_true", help="2-batch teachers and tiny suites (pipeline check only)")
    args = p.parse_args(argv)

    for m in args.models:
        for s in args.seeds:
            ckpt = default_checkpoint(m, "uci", s, root=args.checkpoint_dir)
            if args.retrain or not os.path.exists(ckpt):
                train_mlp_teacher(m, s, ckpt, epochs=1 if args.smoke else args.epochs, lr=args.lr,
                                  batch_size=args.batch_size, max_batches=2 if args.smoke else None)
            for suite in args.suites:
                for metric in args.budget_metric:
                    sargs = ["--model", m, "--dataset", "uci_digits", "--seed", str(s), "--checkpoint", ckpt,
                             "--suite", suite, "--budget_metric", metric, "--no_report"]
                    tag = f"{m}_uci_seed{s}" + ("_smoke" if args.smoke else "")
                    sub = "" if (suite == "main" and metric == "units") else f"{suite}_{metric}"
                    sargs += ["--out_dir", os.path.join(args.results_root, tag, *([sub] if sub else []))]
                    if args.smoke:
                        sargs += ["--smoke", "--cache_dir", os.path.join(args.results_root, tag, "cache")]
                    seed_all(0)
                    suite_mod.run_suite(suite_mod.build_parser().parse_args(sargs))
    table1(args.results_root, args.models, args.seeds, smoke=args.smoke)


if __name__ == "__main__":
    main()
