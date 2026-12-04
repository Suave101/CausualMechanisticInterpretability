"""
Local proxy for the ViT sequential-refit regression (explore_results/VIT_BUDGET_SEQ.md).

No ImageNet locally: CIFAR-10 images upsampled to 224 (calibration: random-resized crops of train images; eval:
bicubic resize of test images, ImageNet normalisation) are fed to the pretrained DeiT; the metric is top-1
agreement with the unpruned teacher's 1000-way ImageNet prediction (and the mean teacher->student KL). This is a
PROXY: absolute numbers are not ImageNet accuracies, only the ranking of the refit variants is used.

Pipeline per case: act-variance selection, per-block counts (global top-k, uniform, or the sensitivity budget
from the stored HPC profile of the same model, seed 0, optionally with the budget fix), LSQ repair
(CR.build_restructured_model, ridge 1e-3), then src.utils.vit_prune.vit_sequential_refit with the variant's
settings (none = no refit).

    python explore_results/vit_budget_diag/seq_proxy.py --model deit_t --profile_root ../CMI-dev/results
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.models.registry import build_model  # noqa: E402
from src.utils import budget as BUD  # noqa: E402
from src.utils import CausalRestructuringMethod as CR  # noqa: E402
from src.utils import selection as SEL  # noqa: E402
from src.utils.structure import CostModel, mask_from_kept  # noqa: E402
from src.utils.vit_prune import global_counts, mlp_counts, vit_sequential_refit  # noqa: E402

SEQ = dict(scope="all", target="stream", ridge=1e-3)  # the HPC vitseq setting
VARIANTS = {
    "none": None,
    "default (all, stream, 1e-3)": {},
    "target local": dict(target="local"),
    "ridge 1e-2": dict(ridge=1e-2),
    "ridge 1e-1": dict(ridge=1e-1),
    "scope consumers (fc2 of pruned blocks)": dict(scope="consumers"),
    "no head refit": dict(classifier=False),
    "head ridge 1e-1": dict(head_ridge=1e-1),
    "cls weight = #patches": dict(cls_weight="T"),
    "token stride 4": dict(token_stride=4),
    "local + no head": dict(target="local", classifier=False),
    "consumers + no head": dict(scope="consumers", classifier=False),
    "samples 512": dict(n=512),
    "samples 512, no head": dict(n=512, classifier=False),
}


def loaders(data_root, n_cal, n_eval, seed=0):
    import torchvision.transforms as T
    from torchvision.datasets import CIFAR10
    norm = T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    bic = T.InterpolationMode.BICUBIC
    tr = T.Compose([T.RandomResizedCrop(224, scale=(0.25, 1.0), interpolation=bic), T.RandomHorizontalFlip(),
                    T.ToTensor(), norm])
    te = T.Compose([T.Resize(224, interpolation=bic), T.ToTensor(), norm])
    g = torch.Generator().manual_seed(seed)
    cal = CIFAR10(data_root, train=True, download=False, transform=tr)
    ev = CIFAR10(data_root, train=False, download=False, transform=te)
    ci = torch.randperm(len(cal), generator=g)[:n_cal].tolist()
    ei = torch.randperm(len(ev), generator=g)[:n_eval].tolist()
    torch.manual_seed(seed)  # fixes the random crops
    cx = torch.stack([cal[i][0] for i in ci])
    ex = torch.stack([ev[i][0] for i in ei])
    return cx, ex


@torch.no_grad()
def logits_of(model, x, mask=None, bs=128):
    out = []
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            out.append((model(xb) if mask is None else model.forward_with_mask(xb, mask)).float().cpu())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deit_t")
    ap.add_argument("--data_root", default=os.path.join("..", "CMI-dev", "data"))
    ap.add_argument("--profile_root", default=os.path.join("..", "CMI-dev", "results"))
    ap.add_argument("--n_cal", type=int, default=2048)
    ap.add_argument("--n_eval", type=int, default=2000)
    ap.add_argument("--cases", nargs="+", default=["global:40", "global:60", "uniform:60", "sens:50", "sens:60",
                                                   "sensfix:50", "sensfix:60"])
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = torch.device("cuda")
    t0 = time.time()
    teacher = build_model(a.model, num_classes=1000, pretrained=True).to(dev).eval()
    cost = CostModel(teacher, (3, 224, 224))
    sizes = cost.sizes
    prunable = BUD.prunable_layers(cost, "mlp")
    cx, ex = loaders(a.data_root, a.n_cal, a.n_eval)
    print(f"[{time.time()-t0:5.0f}s] data {tuple(cx.shape)} / {tuple(ex.shape)}", flush=True)
    t_log = logits_of(teacher, ex)
    t_pred = t_log.argmax(1)
    stats = CR.collect_activation_stats(teacher, [(cx[i:i + 64], None) for i in range(0, len(cx), 64)], dev,
                                        max_samples=a.n_cal)
    scores = SEL.stat_scores(stats, sizes, "actvar")  # VBP's act-variance score
    prof = json.load(open(os.path.join(a.profile_root, f"{a.model}_imagenet_seed0", "vit_mlp", "suite.json")))
    key = [k for k in prof["sensitivity"] if k.startswith("lsq_s1.0")][0]
    sens = {int(l): {float(r): v for r, v in c.items()} for l, c in prof["sensitivity"][key].items()}
    calib = cx.to(dev)
    n_patch = teacher.num_tokens() - 1
    res = {}
    for case in a.cases:
        kind, tgt = case.split(":")
        tgt = float(tgt)
        if kind == "global":
            counts = global_counts(scores, sizes, prunable, "mlp", tgt, cost)
        elif kind == "uniform":
            counts = mlp_counts(cost, prunable, tgt, "uniform")
        else:
            fx = dict(floor="auto", min_keep=0.3) if kind == "sensfix" else {}
            counts = mlp_counts(cost, prunable, tgt, "sens", sens, "greedy", **fx)
        kept = SEL.topk_per_layer(scores, sizes, counts)
        kept = {l: kept[l] for l in prunable}
        cmap = {l: [(u, [u]) for u in kept[l]] for l in prunable}
        mask = mask_from_kept(kept, sizes, device=dev)
        keeps = " ".join(f"{len(kept[l]) / sizes[l]:.2f}" for l in prunable)
        print(f"\n== {a.model} {case}: keep per block {keeps}", flush=True)
        for vname in a.variants:
            v = VARIANTS[vname]
            sub = CR.build_restructured_model(teacher, cmap, "lsq", stats, dev, ridge=1e-3)
            t1 = time.time()
            rep = {}
            if v is not None:
                kw = dict(SEQ, **v)
                if kw.get("cls_weight") == "T":
                    kw["cls_weight"] = float(n_patch)
                n = kw.pop("n", len(calib))
                rep = vit_sequential_refit(sub, teacher, mask, calib[:n], kept, **kw)
            s_log = logits_of(sub, ex, mask)
            agr = 100.0 * (s_log.argmax(1) == t_pred).float().mean().item()
            kl = F.kl_div(F.log_softmax(s_log, 1), F.log_softmax(t_log, 1), log_target=True,
                          reduction="batchmean").item()
            res[f"{case}|{vname}"] = dict(agr=agr, kl=kl, head_resid=rep.get("head"),
                                          fc2_resid=float(np.mean([r for k, r in rep.items() if k.endswith("fc2")]))
                                          if rep else None)
            print(f"  {vname:40s} agr {agr:5.1f}  KL {kl:6.3f}  head resid {rep.get('head', float('nan')):.3f}  "
                  f"({time.time() - t1:4.0f}s)", flush=True)
            del sub
            torch.cuda.empty_cache()
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
