"""
Fast in-memory exploration harness for zero-shot FLOPs-budget pruning variants (not a paper entry point).

Same ingredients as experiment_restructuring_suite.py (budget -> selection -> repair -> BN recalibration ->
evaluation), but every data split is materialised once as GPU tensors, the masked model is evaluated directly
(the suite checks that slicing reproduces it exactly) and the sensitivity profile can be reused from an existing
suite.json. Variants are given as comma-separated key=value strings, e.g.

    sel=causal,budget=sens,alloc=greedy,repair=lsq,seq=none,bn=full        (= the paper's "ours")
    sel=causal,budget=sens,repair=lsq,seq=all,tgt=stream,bn=none

keys: sel     causal | kl | id | thinet | random | hybrid<a> (a*causal-rank + (1-a)*id-rank per layer)
      budget  uniform | sens ;  alloc greedy | dp ;  sensobj kl | acc
      floor   none | auto (subtract the profiles' BN-recal offset) ;  mink  per-layer min keep ratio (default 0)
      repair  lsq | none (per-layer teacher-statistics LSQ, as in the suite)
      seq     none | cons | all  (sequential LSQ refit, src/utils/seqlsq.py) ; tgt local | stream
      sridge  ridge of the sequential refit (default 1e-3) ; ncal  calibration images for it (default 2048)
      bn      full | mean | none  (BN recalibration on 1600 validation images, as in the suite)
      iters   >1: iterative pruning (prune to intermediate budgets, re-score on the pruned model in between)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.DataLoader import get_dataset
from src.models.registry import build_model
from src.utils.CMI_Method import compute_causal_fingerprints_and_scores
from src.utils import CausalRestructuringMethod as CR
from src.utils import selection as SEL
from src.utils import budget as BUD
from src.utils.structure import CostModel, mask_from_kept
from src.utils.repro import seed_all, set_deterministic, file_digest
from src.utils.seqlsq import sequential_refit

DEFAULT = dict(sel="causal", budget="sens", alloc="greedy", sensobj="kl", repair="lsq", seq="none", tgt="local",
               sridge="1e-3", ncal="2048", bn="full", iters="1", floor="none", mink="0")


def parse_variant(s):
    v = dict(DEFAULT)
    for kv in filter(None, s.split(",")):
        k, val = kv.split("=")
        assert k in DEFAULT, k
        v[k] = val
    return v


def materialise(loader, n, device):
    xs, ys, seen = [], [], 0
    for x, y in loader:
        xs.append(x)
        ys.append(y)
        seen += x.shape[0]
        if seen >= n:
            break
    return torch.cat(xs)[:n].to(device), torch.cat(ys)[:n].to(device)


def batches(x, y=None, bs=32):
    return [(x[i:i + bs], None if y is None else y[i:i + bs]) for i in range(0, x.shape[0], bs)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet56")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--targets", type=float, nargs="+", default=[30.0, 50.0, 70.0])
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--sens_json", default=None, help="suite.json whose sensitivity profile to reuse")
    p.add_argument("--cache_dir", default="explore_cache")
    p.add_argument("--out", required=True, help="results json (appended)")
    p.add_argument("--max_cal", type=int, default=8192)
    p.add_argument("--score_batch", type=int, default=2048, help="images per batched-ablation pass")
    p.add_argument("--mem_frac", type=float, default=None, help="cap this process's share of GPU memory")
    args = p.parse_args()

    set_deterministic(0)
    dev = torch.device("cuda")
    if args.mem_frac:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, 0)
    os.makedirs(args.cache_dir, exist_ok=True)
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)

    seed_all(0)
    train_loader, val_loader, test_loader, ncls, _, _ = get_dataset("cifar10", batch_size=32, data_dir=args.data_dir,
                                                                    seed=0)
    seed_all(args.seed)
    model = build_model(args.model, num_classes=ncls, in_dim=3)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
    model = model.to(dev).eval()
    ckpt_id = file_digest(args.checkpoint)
    tag = f"{args.model}_cifar10_seed{args.seed}"
    cache_id = f"{tag}_{ckpt_id}"

    seed_all(0)
    need_cal = max([int(parse_variant(v)["ncal"]) for v in args.variants] + [2048])
    cal_x, cal_y = materialise(train_loader, min(need_cal, args.max_cal), dev)
    val_x, _ = materialise(val_loader, 1600, dev)
    test_x, test_y = materialise(test_loader, 10 ** 9, dev)
    log(f"data: cal {tuple(cal_x.shape)} val {tuple(val_x.shape)} test {tuple(test_x.shape)}")

    with torch.no_grad():
        t_pred = torch.cat([model(test_x[i:i + 1000]).argmax(1) for i in range(0, len(test_x), 1000)])
    teacher_acc = 100.0 * (t_pred == test_y).float().mean().item()
    cost = CostModel(model, (3, 32, 32))
    sizes = cost.sizes
    prunable = sorted(BUD.prunable_layers(cost, "flops"))
    log(f"{tag} teacher acc {teacher_acc:.2f}; {len(prunable)} prunable layers")

    # ---- scores --------------------------------------------------------------------------------------------
    fps, cscores, umap = compute_causal_fingerprints_and_scores(
        model, batches(val_x), dev, max_profile_samples=256, cache_dir=args.cache_dir,
        model_id=f"{cache_id}_p256_int", score_layers=prunable, max_batch=args.score_batch)
    cscores = np.asarray(cscores, dtype=np.float64)
    seed_all(0)
    act_stats = CR.collect_activation_stats(model, batches(cal_x[:2048]), dev, max_samples=2048)
    score_cache = {"causal": cscores}

    def get_scores(sel, m=None, mask=None):
        m = m or model
        if sel in score_cache and m is model:
            return score_cache[sel]
        if sel in ("causal", "kl"):
            assert mask is None
            sc = m.ablation_scores_fast(val_x[:256], layers=prunable, max_batch=args.score_batch,
                                        metric="kl" if sel == "kl" else "cos")
            sc = np.nan_to_num(sc, nan=0.0)
        elif sel == "id":
            sc = SEL.id_scores(act_stats, sizes, layers=set(prunable))
        elif sel == "thinet":
            sc = SEL.thinet_scores(model, act_stats, sizes, layers=set(prunable))
        elif sel == "random":
            sc = SEL.random_scores(sum(sizes), (args.seed, 0))
        elif sel.startswith("hybrid"):
            a = float(sel[len("hybrid"):] or 0.5)
            c, d = get_scores("causal"), get_scores("id")
            sc, off = np.zeros(sum(sizes)), 0
            for n in sizes:
                rc = np.argsort(np.argsort(c[off:off + n])) / max(1, n - 1)
                rd = np.argsort(np.argsort(d[off:off + n])) / max(1, n - 1)
                sc[off:off + n] = a * rc + (1 - a) * rd
                off += n
        else:
            raise ValueError(sel)
        if m is model:
            score_cache[sel] = sc
        return sc

    # ---- sensitivity ---------------------------------------------------------------------------------------
    sens_cache = {}

    def get_sens(obj):
        if obj in sens_cache:
            return sens_cache[obj]
        key = f"lsq_s1.0_w0.5_{obj}_r0.001_bnfull_p256_c2048"
        prof = None
        if args.sens_json and os.path.exists(args.sens_json):
            prof = json.load(open(args.sens_json)).get("sensitivity", {}).get(key)
            if prof:
                log(f"sensitivity {key} from {args.sens_json}")
        path = os.path.join(args.cache_dir, f"{cache_id}_sens_{key}.json")
        if not prof and os.path.exists(path):
            prof = json.load(open(path))
        if not prof:
            log(f"profiling sensitivity {key} (in-memory)...")
            t = time.time()
            seed_all(0)
            res = CR.profile_layer_sensitivity(model, fps, cscores, umap, batches(cal_x, cal_y), dev, reserve_share=1.0,
                                               causal_weight=0.5, fold_mode="lsq", act_stats=act_stats,
                                               layers=set(prunable), objective=obj, ridge=1e-3, bn_mode="full")
            prof = {str(l): {str(r): v for r, v in c.items()} for l, c in res.items()}
            json.dump(prof, open(path, "w"))
            log(f"  done in {time.time() - t:.0f}s")
        sens_cache[obj] = {int(l): {float(r): v for r, v in c.items()} for l, c in prof.items()}
        return sens_cache[obj]

    # ---- evaluation ----------------------------------------------------------------------------------------
    @torch.no_grad()
    def evaluate(sub, mask):
        sub.eval()
        preds = torch.cat([sub.forward_with_mask(test_x[i:i + 1000], mask).argmax(1)
                           for i in range(0, len(test_x), 1000)])
        return (100.0 * (preds == test_y).float().mean().item(), 100.0 * (preds == t_pred).float().mean().item())

    def run(vs, target):
        v = parse_variant(vs)
        t = time.time()
        sens = get_sens(v["sensobj"]) if v["budget"] == "sens" else None
        if v["budget"] == "uniform":
            counts = BUD.uniform_counts(cost, "flops", target)
        else:
            fn = BUD.dp_counts if v["alloc"] == "dp" else BUD.greedy_counts
            counts = fn(cost, "flops", target, sens, floor=None if v["floor"] == "none" else v["floor"],
                        min_keep=float(v["mink"]))
        iters = int(v["iters"])
        if iters <= 1:
            kept = SEL.topk_per_layer(get_scores(v["sel"]), sizes, counts)
        else:
            # iterative: shrink geometrically towards counts, re-score on the LSQ-repaired pruned model each step
            # (scores of the masked student via its own forward; mask applied through a frozen copy)
            kept = {l: list(range(n)) for l, n in enumerate(sizes)}
            sc = get_scores(v["sel"])
            for it in range(1, iters + 1):
                frac = it / iters
                c_it = {l: int(round(sizes[l] - frac * (sizes[l] - counts[l]))) for l in counts}
                kept_new = {}
                off = 0
                for l, n in enumerate(sizes):
                    if l in c_it:
                        cand = kept[l]
                        s = sc[off:off + n][cand]
                        kept_new[l] = sorted(np.asarray(cand)[np.argsort(-s, kind="stable")[:c_it[l]]].tolist())
                    else:
                        kept_new[l] = kept[l]
                    off += n
                kept = kept_new
                if it < iters:
                    cmap = {l: [(u, [u]) for u in kept[l]] for l in counts}
                    stu = CR.build_restructured_model(model, cmap, "lsq", act_stats, dev)
                    mk = mask_from_kept(kept, sizes, device=dev)
                    CR.recalibrate_batchnorm(stu, batches(val_x), mk, dev, mode="full")
                    sc = masked_scores(stu, mk, v["sel"])
        cmap = {l: [(u, [u]) for u in kept[l]] for l in counts}
        mask = mask_from_kept(kept, sizes, device=dev)
        sub = CR.build_restructured_model(model, cmap, v["repair"] if v["repair"] != "none" else "none",
                                          act_stats, dev)
        if v["seq"] != "none":
            ncal = int(v["ncal"])
            sequential_refit(sub, model, mask, cal_x[:ncal], kept, scope={"cons": "consumers", "all": "all"}[v["seq"]],
                             target=v["tgt"], ridge=float(v["sridge"]))
        CR.recalibrate_batchnorm(sub, batches(val_x), mask, dev, mode=v["bn"])
        acc, agr = evaluate(sub, mask)
        keeps = [len(kept[l]) for l in range(len(sizes))]
        rep = cost.report(keeps)
        row = dict(model=args.model, seed=args.seed, variant=vs, target=target, zs_acc=acc, zs_agr=agr,
                   flops_pct=rep["flops_pct"], params_pct=rep["params_pct"], time_s=time.time() - t,
                   teacher_acc=teacher_acc)
        log(f"{vs:70s} {target:4.0f} acc {acc:6.2f} agr {agr:6.2f} FLOPs {rep['flops_pct']:5.1f}% ({row['time_s']:.0f}s)")
        rows = json.load(open(args.out)) if os.path.exists(args.out) else []
        rows.append(row)
        json.dump(rows, open(args.out, "w"), indent=1)

    @torch.no_grad()
    def masked_scores(stu, mk, sel):
        """Ablation scores of the pruned student: zero one unit on top of the mask (slow path, prunable only)."""
        base_z = stu.forward_with_mask(val_x[:256], mk)
        base = torch.log_softmax(base_z, 1)
        sc = np.zeros(sum(sizes))
        off = 0
        for l, n in enumerate(sizes):
            if l in prunable:
                for u in range(n):
                    if mk[off + u] == 0:
                        continue
                    m2 = mk.clone()
                    m2[off + u] = 0
                    z = stu.forward_with_mask(val_x[:256], m2)
                    if sel == "kl":
                        sc[off + u] = (base.exp() * (base - torch.log_softmax(z, 1))).sum(1).mean().item()
                    else:
                        sc[off + u] = 1 - torch.nn.functional.cosine_similarity(base_z, z, dim=1).mean().item()
            off += n
        return sc

    for vs in args.variants:
        for target in args.targets:
            run(vs, target)
    log("done")


if __name__ == "__main__":
    main()
