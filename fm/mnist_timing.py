"""MNIST-scale timing probe for FM-1 (not a paper result).

Trains an FC_MLP 784-[100]x5-10 (LiNNA/ERAN scale) for 2 epochs, builds a 50%-units student with the
repo's LSQ repair (top-activation-variance kept units per layer, no causal scores), and times the
difference-graph bounds for a few properties.

    python -m fm.mnist_timing --data /home/suave101/fm/data --out fm/results/mnist_timing.json
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.mlp import FC_MLP  # noqa: E402
from fm.nets import plain_mlp, check_plain  # noqa: E402
from fm.certify import certify_delta, certify_top1, pgd_delta  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="/home/suave101/fm/data")
    p.add_argument("--n", type=int, default=5)
    p.add_argument("--width", type=int, default=100)
    p.add_argument("--depth", type=int, default=5)
    p.add_argument("--out", default="fm/results/mnist_timing.json")
    a = p.parse_args(argv)
    import torchvision
    import torchvision.transforms as tr
    import src.utils.CausalRestructuringMethod as CR
    from src.utils.structure import mask_from_kept
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    flat = tr.Compose([tr.ToTensor(), tr.Lambda(lambda x: x.view(-1))])
    tr_ds = torchvision.datasets.MNIST(a.data, train=True, download=True, transform=flat)
    te_ds = torchvision.datasets.MNIST(a.data, train=False, download=True, transform=flat)
    tl = torch.utils.data.DataLoader(tr_ds, batch_size=128, shuffle=True)
    m = FC_MLP(784, [a.width] * a.depth, 10).to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(2):
        for x, y in tl:
            opt.zero_grad()
            nn.functional.cross_entropy(m(x.to(dev)), y.to(dev)).backward()
            opt.step()
    m.eval()
    Xte = torch.stack([te_ds[i][0] for i in range(2000)])
    yte = torch.tensor([te_ds[i][1] for i in range(2000)])
    stats = CR.collect_activation_stats(m, tl, dev, max_samples=4096)
    cmap, kept = {}, {}
    for l in range(a.depth):
        var = torch.diagonal(stats[l][1])
        K = sorted(torch.argsort(var, descending=True)[: a.width // 2].tolist())
        cmap[l], kept[l] = [(k, [k]) for k in K], K
    sub = CR.build_restructured_model(m, cmap, "lsq", stats, dev).eval()
    mask = mask_from_kept(kept, [a.width] * a.depth)
    m, sub = m.cpu(), sub.cpu()
    T, S = plain_mlp(m), plain_mlp(sub, mask)
    check_plain(sub, mask, S, Xte)
    with torch.no_grad():
        tp, sp = T(Xte).argmax(1), S(Xte).argmax(1)
    res = {"arch": f"784-[{a.width}]x{a.depth}-10", "teacher_acc": 100 * (tp == yte).float().mean().item(),
           "student_acc": 100 * (sp == yte).float().mean().item(),
           "agreement": 100 * (tp == sp).float().mean().item(), "device": dev, "rows": []}
    idx = torch.nonzero(tp == yte).flatten()[: a.n]
    X, c = Xte[idx], tp[idx]
    for eps in (0.002, 0.005, 0.01):
        row = {"eps": eps}
        for meth in ("CROWN", "alpha-CROWN"):
            times, deltas = [], []
            for i in range(len(X)):
                t = time.time()
                r = certify_delta(T, S, X[i:i + 1], eps, method=meth, device=dev)
                times.append(time.time() - t)
                deltas.append(r["delta"].item())
            row[meth] = {"median_time_s": sorted(times)[len(times) // 2], "median_delta": sorted(deltas)[len(deltas) // 2]}
            t1 = certify_top1(T, S, X, c, eps, method=meth, device=dev)
            row[meth]["top1_cert_pct"] = 100 * t1["certified"].float().mean().item()
            if meth == "alpha-CROWN":
                lb = pgd_delta(T, S, X, eps, device=dev)["delta_lb"]
                assert torch.all(lb <= torch.tensor(deltas) + 1e-4)
                row["pgd_lb_median"] = lb.median().item()
        res["rows"].append(row)
        print(json.dumps(row), flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}))


if __name__ == "__main__":
    main()
