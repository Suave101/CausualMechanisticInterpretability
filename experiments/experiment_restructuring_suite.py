"""
Restructuring suite. Every configuration goes through the same pipeline:

    per-layer budget -> selection (which units) -> repair (LSQ / sqrt-fold / none) -> BN recalibration
    -> physical slicing of non-coupled layers -> evaluation (accuracy, teacher agreement, MACs, params)

Suites (--suite):
  main       our method and its variants plus the paper's controls (units mode also runs DeepAbstract and
             the original per-unit configs exactly as in the paper)
  baselines  selection criteria (L1, BN-gamma, Taylor, HRank, CHIP, FPGM, activation variance/energy, random,
             ID/pivoted QR, ThiNet, top-score, k-means) x {uniform ratio, our sensitivity budget}
             x {LSQ repair, no repair (mask only)}; DeepAbstract in units mode
  ablations  one factor at a time around our method: causal weight, reserve share, profile/calibration
             samples, ridge, BN recalibration, fold, budget objective, allocator (greedy vs DP)
             (FLOPs budget, conv models: DeepAbstract's clustering as one more selector)
  finetune   KD fine-tuning (--finetune_epochs) of the sliced models of our method and the strongest
             baselines; zero-shot and fine-tuned accuracy
  vit        vision transformers (--model vit_b_16 | deit_t | deit_s | deit_b ..., --dataset imagenet): MLP-neuron
             pruning; our method vs VBP (variance + mean-shift, global ranking), DVBP + OB2C (denoised variance +
             LSQ, global ranking) and the usual selectors (VIT_CONFIGS; --vit_configs to subset). See
             explore_results/TRANSFORMERS.md

Budgets (--budget_metric):
  units  targets are % of units kept (legacy; residual-stream channels are masked, not removed)
  flops  targets are % FLOPs (MAC) reduction; only non-coupled (block-internal / VGG / MLP) layers are
         pruned and physically removed, residual-stream channels are kept. Every method gets per-layer
         counts that hit the target within 0.5% of the unpruned MACs.
  mlp    (transformers) targets are % of the prunable units (MLP hidden neurons) removed -- the "pruning ratio"
         of VBP / DVBP; same prunable layers and slicing as flops. In a ViT every hidden neuron costs the same
         MACs, so a ratio p is exactly p x (MLP share of the MACs) FLOPs reduction.
Budgets (--budgets / configs): uniform (same ratio per layer), sens (our sensitivity allocation) and global
(rank all prunable units by the selection score and keep the global top-k, the VBP / DVBP allocation).

Results are appended to <out_dir>/suite.json after every row, so a restarted (or requeued) job skips
everything already finished; a resume is refused if the run configuration changed.

    python experiments/experiment_restructuring_suite.py --model resnet56 --dataset cifar10 --seed 0 \\
        --suite baselines --budget_metric flops

Defaults: teacher checkpoints/v2/<model>_<dataset>_seed<N>.pth (ImageNet: torchvision IMAGENET1K_V1
weights; the seed then selects the calibration subset), outputs results/<model>_<dataset>_seed<N>/ for
main/units and results/<model>_<dataset>_seed<N>/<suite>_<metric>/ otherwise; caches in cache/ keyed by
model, dataset, seed, checkpoint content hash and sample counts.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.DataLoader import get_dataset, get_synthetic_dataset
from src.models.registry import (CIFAR_MODELS, MLP_MODELS, IMAGENET_MODELS, DISPLAY_NAMES, DATASET_NAMES,
                                 build_model, default_checkpoint)
from src.utils.CMI_Method import compute_causal_fingerprints_and_scores
from src.utils import CausalRestructuringMethod as CR
from src.utils import selection as SEL
from src.utils import budget as BUD
from src.utils.structure import (CostModel, slice_model, reduce_mask, kept_by_layer, mask_from_kept,
                                 measure_latency)
from src.utils.DeepAbstractBaseline import run_deepabstract_baseline
from src.utils.FineTuningMethod import fine_tune_submodel
from src.utils.repro import seed_all, set_deterministic, file_digest
from src.models.registry import VIT_MODELS

# Legacy (units mode, paper tables): name, fold_mode, sensitivity budget, reserve share s
CONFIGS = [
    ("Causal (fold)", "sqrt", False, 0.3),
    ("Causal + budget", "sqrt", True, 0.3),
    ("Causal + LSQ", "lsq", False, 0.3),
    ("Causal + LSQ + budget (s=0.3)", "lsq", True, 0.3),
    ("Causal + LSQ + budget (s=1)", "lsq", True, 1.0),
]
CONTROLS = ["topscore", "kmeans", "random"]
CONTROL_NAMES = {"topscore": "Top-score + LSQ (uniform)", "kmeans": "k-means + LSQ", "random": "Random + LSQ"}
OURS = "Causal + LSQ + budget (s=1)"

# Generic configs (FLOPs mode main suite): same names as the legacy rows they correspond to
# (id = short key for --main_configs)
MAIN_FLOPS = [
    dict(id="ours", name="Causal + LSQ + budget (s=1)", sel="causal", share=1.0, fold="lsq", budget="sens"),
    dict(id="s03", name="Causal + LSQ + budget (s=0.3)", sel="causal", share=0.3, fold="lsq", budget="sens"),
    dict(id="lsq", name="Causal + LSQ", sel="causal", share=0.3, fold="lsq", budget="uniform"),
    dict(id="budget", name="Causal + budget", sel="causal", share=0.3, fold="sqrt", budget="sens"),
    dict(id="fold", name="Causal (fold)", sel="causal", share=0.3, fold="sqrt", budget="uniform"),
    dict(id="topscore", name="Top-score + LSQ (uniform)", sel="causal", share=1.0, fold="lsq", budget="uniform"),
    dict(id="kmeans", name="k-means + LSQ", sel="kmeans", fold="lsq", budget="uniform"),
    dict(id="random", name="Random + LSQ", sel="random", fold="lsq", budget="uniform"),
]
BASELINE_METHODS = ["l1", "bn", "taylor", "hrank", "chip", "fpgm", "actvar", "actenergy", "random", "id", "thinet",
                    "causal", "kmeans"]
# FLOPs budget, conv models: DeepAbstract (Ashok et al. 2020) as a selector -- k-means on its pooled activations,
# representative nearest each centroid -- under the same per-layer counts, repairs and budgets as the others.
# (Units mode keeps the paper's standalone DeepAbstract rows.)
DA_FLOPS_METHOD = "deepabstract"
FT_METHODS = ["causal", "taylor", "chip", "l1", "id"]
# Vision transformers (--suite vit): id, row name, selection, repair, budget.
#   repairs: lsq (= DVBP's OB2C update, see src/utils/vit_prune.py), meanshift (VBP: mean into the fc2 bias), none
#   selections: causal (ours), actvar (VBP), dvbp (DVBP hybrid denoised variance), l1 (magnitude), taylor (gradient
#   saliency; the structured SNIP analogue), random, id
VIT_CONFIGS = [
    dict(id="ours", name="Causal + LSQ + budget (s=1)", sel="causal", fold="lsq", budget="sens"),
    dict(id="causal_global", name="Causal + LSQ (global)", sel="causal", fold="lsq", budget="global"),
    dict(id="causal_uniform", name="Top-score + LSQ (uniform)", sel="causal", fold="lsq", budget="uniform"),
    dict(id="causal_mask", name="Causal + mask + budget", sel="causal", fold="none", budget="sens"),
    dict(id="vbp", name="VBP (Act-variance + mean-shift, global)", sel="actvar", fold="meanshift", budget="global"),
    dict(id="dvbp", name="DVBP + OB2C (denoised var + LSQ, global)", sel="dvbp", fold="lsq", budget="global"),
    dict(id="actvar_lsq", name="Act-variance + LSQ (global)", sel="actvar", fold="lsq", budget="global"),
    dict(id="actvar_sens", name="Act-variance + LSQ (budget)", sel="actvar", fold="lsq", budget="sens"),
    dict(id="dvbp_sens", name="DVBP score + LSQ (budget)", sel="dvbp", fold="lsq", budget="sens"),
    dict(id="causal_meanshift", name="Causal + mean-shift + budget", sel="causal", fold="meanshift", budget="sens"),
    dict(id="l1_mask", name="L1-norm + mask (global)", sel="l1", fold="none", budget="global"),
    dict(id="l1", name="L1-norm + LSQ (uniform)", sel="l1", fold="lsq", budget="uniform"),
    dict(id="taylor_mask", name="Taylor-FO + mask (global)", sel="taylor", fold="none", budget="global"),
    dict(id="taylor", name="Taylor-FO + LSQ (global)", sel="taylor", fold="lsq", budget="global"),
    dict(id="random", name="Random + LSQ (uniform)", sel="random", fold="lsq", budget="uniform"),
    dict(id="id", name="ID (QR) + LSQ (uniform)", sel="id", fold="lsq", budget="uniform"),
]
ABLATION_GRID = {
    "causal_weight": [0.0, 0.25, 0.5, 0.75, 1.0],
    "reserve_share": [0.0, 0.3, 0.5, 0.7, 1.0],
    "profile_samples": [64, 256, 1024, 4096],
    "calib_samples": [256, 2048, 8192],
    "ridge": [1e-4, 1e-3, 1e-2],
    "bn_recal": ["full", "mean", "none"],
    "fold": ["lsq", "sqrt", "none"],
    "objective": ["kl", "acc"],
    "allocator": ["greedy", "dp"],
}

quiet = lambda: contextlib.redirect_stdout(io.StringIO())


def dataset_tag(dataset):
    """Short dataset name used in file names (uci_digits -> uci)."""
    return "uci" if dataset == "uci_digits" else dataset


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="resnet18", choices=CIFAR_MODELS + MLP_MODELS + IMAGENET_MODELS)
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100", "uci_digits", "imagenet"])
    p.add_argument("--seed", type=int, default=0, help="teacher seed (ImageNet: calibration-subset seed)")
    p.add_argument("--suite", default="main", choices=["main", "baselines", "ablations", "finetune", "vit"])
    p.add_argument("--budget_metric", default="units", choices=["units", "flops", "mlp"])
    p.add_argument("--checkpoint", default=None, help="default: checkpoints/v2/<model>_<dataset>_seed<N>.pth")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--cache_dir", default=None, help="default: $CMI_CACHE_DIR or cache/ (<out_dir>/cache with --smoke)")
    p.add_argument("--data_dir", default="./data")
    p.add_argument("--imagenet_root", default=os.environ.get("IMAGENET_ROOT") or
                   os.path.join(os.environ.get("AIP_DATASETS", "/shared/datasets"), "imagenet-1k"),
                   help="ImageFolder root with train/ and val/ (ImageFolder or tar shards; default $IMAGENET_ROOT, else $AIP_DATASETS/imagenet-1k)")
    p.add_argument("--imagenet_calib", type=int, default=4096, help="seeded ImageNet-train subset for scores/LSQ/BN")
    p.add_argument("--imagenet_format", default=os.environ.get("IMAGENET_FORMAT", "auto"), choices=["auto", "folder", "wds"],
                   help="folder = ImageFolder train/ val/; wds = tar shards (default $IMAGENET_FORMAT or auto-detect)")
    p.add_argument("--imagenet_train_pattern", default=os.environ.get("IMAGENET_TRAIN_PATTERN"),
                   help="glob (relative to the root) of train shards, e.g. 'train/imagenet-train-*.tar'")
    p.add_argument("--imagenet_val_pattern", default=os.environ.get("IMAGENET_VAL_PATTERN"),
                   help="glob (relative to the root) of validation shards")
    p.add_argument("--imagenet_stage_dir", default=os.environ.get("IMAGENET_STAGE_DIR"),
                   help="copy the shards used to this node-local dir first (e.g. $TMPDIR or /localscratch/$USER)")
    p.add_argument("--targets", type=float, nargs="+", default=None,
                   help="units: %% kept (default 10 20 30 50 80; MLP adds 5); flops: %% FLOPs reduction (default 30 50 70)")
    # method hyper-parameters (defaults = the paper's)
    p.add_argument("--profile_samples", type=int, default=256, help="validation samples for causal scores/fingerprints")
    p.add_argument("--calib_samples", type=int, default=2048, help="training samples for LSQ statistics")
    p.add_argument("--calib_total", type=int, default=0,
                   help="calibration-size sweep: one total budget N of calibration images. Every component that consumes "
                        "calibration images (causal scores, LSQ/activation statistics, BN re-estimation / profile set, "
                        "sequential refit, side scores) uses min(its default, N), and the images are the first N of one "
                        "fixed per-seed permutation of each calibration pool (nested: N1 < N2 gives a subset). Enters the "
                        "cache keys, profile keys and run_config. 0 = off (default, unchanged). "
                        "explore_results/CALIBSIZE_PLAN.md")
    p.add_argument("--calib_seed", type=int, default=None,
                   help="--calib_total only: seed of the calibration permutation (default --seed; on CIFAR --seed "
                        "stays the teacher seed)")
    p.add_argument("--causal_weight", type=float, default=0.5)
    p.add_argument("--reserve_share", type=float, default=1.0, help="share s of our method (ablation base)")
    p.add_argument("--ridge", type=float, default=1e-3, help="LSQ ridge lambda scale")
    p.add_argument("--bn_recal", default="full", choices=["full", "mean", "none"])
    p.add_argument("--budget_objective", default="kl", choices=["kl", "acc"])
    p.add_argument("--allocator", default="greedy", choices=["greedy", "dp"])
    p.add_argument("--budget_floor", default="none", choices=["none", "auto"],
                   help="sensitivity budget: subtract the layer-independent offset of the profiles (BN re-estimation floor, explore_results/R50_BUDGET.md) before allocating; none = paper behaviour")
    p.add_argument("--budget_min_keep", type=float, default=0.0,
                   help="sensitivity budget: per-layer keep-ratio floor (max prune 1 - x); 0 = paper behaviour")
    p.add_argument("--profile_ref", default="teacher", choices=["teacher", "bnrecal"],
                   help="sensitivity profile reference. teacher = paper (KL vs the unmodified teacher, every point re-estimates "
                        "all BN statistics on fresh augmented train batches, keep 1.0 stored as 0). bnrecal = unified "
                        "profiler: fixed seeded eval-transform batches (validation loader) for the BN re-estimation, KL "
                        "vs the teacher after the same re-estimation with nothing pruned (keep 1.0 = 0 by construction); "
                        "implies --fixed_data. explore_results/REVIEW_FIX_PROFILER.md")
    p.add_argument("--profile_recal_data", default="eval", choices=["eval", "train"],
                   help="--profile_ref bnrecal only: images for the BN re-estimation of the reference and of every profile "
                        "point. eval = the validation loader's eval-transform images (default, unchanged); train = seeded "
                        "augmented training images (CIFAR). The KL images stay the default ones. "
                        "explore_results/CAMPAIGN_WINTER.md")
    p.add_argument("--profile_recal_images", type=int, default=0,
                   help="--profile_ref bnrecal only: number of BN re-estimation images (rounded up to whole batches); "
                        "0 = default (10 batches: 320 on CIFAR, 1280 on ImageNet). The KL images stay the default ones")
    p.add_argument("--fixed_data", action="store_true",
                   help="reseed the training loader before every calibration draw (LSQ statistics, sensitivity profile, "
                        "sequential-refit images) so a result does not depend on what the run computed before it "
                        "(suite, config order, resume); default off = paper behaviour")
    p.add_argument("--seq_refit", default="none", choices=["none", "consumers", "all"],
                   help="sequential (error-propagating) LSQ refit after the repair (src/utils/seqlsq.py); "
                        "none = paper behaviour")
    p.add_argument("--seq_target", default="stream", choices=["local", "stream"],
                   help="stream: residual-stream producers also absorb the shortcut drift")
    p.add_argument("--seq_ridge", type=float, default=1e-3)
    p.add_argument("--seq_samples", type=int, default=2048, help="training images for the sequential refit")
    p.add_argument("--seq_bn", default="none", choices=["full", "mean", "none"],
                   help="BN recalibration of the final model when --seq_refit is used (the refit already keeps "
                        "the teacher's BN statistics valid); the sensitivity profile still uses --bn_recal")
    p.add_argument("--sens_from", nargs="+", default=None,
                   help="suite.json file(s) of earlier runs on the same teacher (e.g. the paper's main_flops run) "
                        "whose layer-sensitivity profiles are reused instead of re-profiled; entries are only "
                        "taken when the checkpoint hash and smoke/synthetic settings match. Missing files are skipped")
    p.add_argument("--taylor_samples", type=int, default=1024)
    p.add_argument("--hrank_samples", type=int, default=256)
    p.add_argument("--chip_samples", type=int, default=64)
    p.add_argument("--methods", nargs="+", default=None,
                   help=f"baselines subset (default {' '.join(BASELINE_METHODS)}, plus {DA_FLOPS_METHOD} with a FLOPs "
                        "budget on conv models)")
    p.add_argument("--main_configs", nargs="+", default=None, choices=[c["id"] for c in MAIN_FLOPS],
                   help="FLOPs main suite: run only these configs (default all)")
    p.add_argument("--budgets", nargs="+", default=["uniform", "sens"], choices=["uniform", "sens", "global"])
    p.add_argument("--repairs", nargs="+", default=["lsq", "none"], choices=["lsq", "none", "meanshift"])
    p.add_argument("--vit_configs", nargs="+", default=None, choices=[c["id"] for c in VIT_CONFIGS],
                   help="--suite vit: run only these configs (default all)")
    p.add_argument("--seq_head", default="refit", choices=["refit", "keep"],
                   help="ViT sequential refit: refit the classifier on the student's cls features (refit) or keep the "
                        "repaired one (keep: no 1000-way fit from --seq_samples cls rows, explore_results/VIT_BUDGET_SEQ.md)")
    p.add_argument("--seq_cls_weight", type=float, default=1.0,
                   help="ViT sequential refit: weight of the cls-token rows in the block fits (1 = paper behaviour)")
    p.add_argument("--seq_stream_weight", default="div", choices=["div", "g2"],
                   help="conv sequential refit, residual-stream target: div = drift / BN gain in pre-BN space (paper); "
                        "g2 = post-BN fit, g^2-weighted with the ridge in post-BN units (src/utils/seqlsq.py)")
    p.add_argument("--seq_head_ridge", type=float, default=None,
                   help="ViT sequential refit: ridge of the classifier fit (default --seq_ridge; unused with --seq_head keep)")
    p.add_argument("--dump_kept", default=None,
                   help="diagnostics: write the kept units of every row run here to this JSON file "
                        "({'<config>|<target>': {layer: [unit indices]}}; experiments/vit_kept_unit_stats.py)")
    p.add_argument("--seq_offload", action="store_true",
                   help="ViT sequential refit: keep the residual streams of the calibration images on the CPU")
    p.add_argument("--ablations", nargs="+", default=None, help=f"subset of {' '.join(ABLATION_GRID)}")
    p.add_argument("--finetune_epochs", type=int, default=0)
    p.add_argument("--ft_methods", nargs="+", default=FT_METHODS)
    p.add_argument("--ft_budget", default="sens", choices=["uniform", "sens"])
    p.add_argument("--ft_lr", type=float, default=0.01)
    p.add_argument("--ft_optimizer", default="sgd", choices=["sgd", "adam"])
    # execution
    p.add_argument("--batch_size", type=int, default=None, help="default 32 (CIFAR/MLP), 128 (ImageNet)")
    p.add_argument("--eval_batch_size", type=int, default=None, help="default = batch_size (CIFAR), 256 (ImageNet)")
    p.add_argument("--score_batch", type=int, default=None, help="images per batched-ablation pass (default 2048; ImageNet 1024, sized for an A100-40GB under fp16)")
    p.add_argument("--amp", action="store_true", help="autocast fp16 for ablation scoring (CUDA; default on for ImageNet)")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--joint_kl_images", type=int, default=0,
                   help="also record kl_vs_teacher: mean KL(teacher || final pruned model) over the first N calibration "
                        "images (the profiling/BN loader, eval transforms) for every row; 0 = off (default, unchanged). "
                        "explore_results/CAMPAIGN_WINTER.md (minkeep_sweep)")
    p.add_argument("--latency", action="store_true", help="measure dense latency (batch 1 and 64) of every sliced model")
    p.add_argument("--smoke", action="store_true", help="tiny sample counts and a test subset, for checking the pipeline only")
    p.add_argument("--synthetic_data", action="store_true", help="random tensors instead of the dataset (smoke tests only)")
    p.add_argument("--random_teacher", action="store_true", help="random weights instead of a checkpoint (smoke tests only)")
    p.add_argument("--no_report", action="store_true", help="skip plots/markdown")
    return p


def resolve_paths(args):
    tag = f"{args.model}_{dataset_tag(args.dataset)}_seed{args.seed}"
    ckpt = args.checkpoint or default_checkpoint(args.model, dataset_tag(args.dataset), args.seed)
    sub = "" if (args.suite == "main" and args.budget_metric == "units") else f"{args.suite}_{args.budget_metric}"
    out_dir = args.out_dir or os.path.join("results", tag + ("_smoke" if args.smoke else ""), *([sub] if sub else []))
    cache_dir = args.cache_dir or (os.path.join(out_dir, "cache") if args.smoke else os.environ.get("CMI_CACHE_DIR", "cache"))
    return tag, ckpt, out_dir, cache_dir


def bnrecal_profile_loader(train_loader, val_loader, n_default, n_recal, data, kl_samples, seed, num_workers=0,
                           nested=False):
    """Profile loader for --profile_recal_data / --profile_recal_images (unified profiler only).

    The unified profiler takes the first recal_batches x batch_size images of one pass for the BN re-estimation and
    the next kl_samples images for the KL. By default (validation loader) the KL images are
    val[n_default : n_default + kl_samples]. This returns one unshuffled loader of exactly n_recal + kl_samples images
    whose KL part is those same images, so a variant changes only the re-estimation set:
      eval:  val[:n_default] (its first n_recal if fewer), then val[n_default + kl_samples:] for any extra images;
      train: n_recal augmented training images, indices = first n_recal of a permutation seeded by `seed`.
    data eval with n_recal = n_default gives exactly the default images (tests/test_profile_recal_variants.py).
    Augmentation randomness comes from the global torch RNG, which the profiler reseeds before drawing.
    nested (--calib_total): the loaders already hold the first N images of the calibration permutations; the
    re-estimation set is their first min(n_recal, N) images (train or eval), the KL set the images
    [min(N, n_default + kl) - kl, min(N, n_default + kl)) of the validation pool (= the default slice when N is large
    enough, else the last kl images, overlapping the eval re-estimation set). Returns (loader, n_recal, n_kl)."""
    from torch.utils.data import ConcatDataset
    val_ds = val_loader.dataset
    if nested:
        src = train_loader.dataset if data == "train" else val_ds
        recal = Subset(src, range(min(n_recal, len(src))))
        hi = min(len(val_ds), n_default + kl_samples)
        kl = Subset(val_ds, range(max(0, hi - kl_samples), hi))
        return (DataLoader(ConcatDataset([recal, kl]), batch_size=val_loader.batch_size, shuffle=False,
                           num_workers=num_workers), len(recal), len(kl))
    extra = max(0, n_recal - n_default) if data == "eval" else 0
    need = n_default + kl_samples + extra
    if len(val_ds) < need:
        raise ValueError(f"validation set has {len(val_ds)} images; {need} needed for {n_recal} {data} recal images")
    kl = Subset(val_ds, range(n_default, n_default + kl_samples))
    if data == "eval":
        idx = list(range(min(n_recal, n_default))) + list(range(n_default + kl_samples, need))
        recal = Subset(val_ds, idx)
    elif data == "train":
        tr = train_loader.dataset
        if len(tr) < n_recal:
            raise ValueError(f"training set has {len(tr)} images; {n_recal} recal images requested")
        recal = Subset(tr, np.random.default_rng(int(seed)).permutation(len(tr))[:n_recal].tolist())
    else:
        raise ValueError(f"unknown recal data {data}")
    return DataLoader(ConcatDataset([recal, kl]), batch_size=val_loader.batch_size, shuffle=False,
                      num_workers=num_workers)


@torch.no_grad()
def joint_kl(student_fn, loader, n_images, device, teacher_logits=None, teacher_fn=None):
    """Mean KL(teacher || student) over the first n_images of an unshuffled loader (per-image KL, natural log).

    Pass the teacher's logits of the same images (cached across rows) or a teacher_fn to compute them; returns
    (kl, teacher_logits). --joint_kl_images, tests/test_campaign_plans.py"""
    xs_t, kls, n = [], [], 0
    for x, _ in loader:
        x = x[:n_images - n].to(device)
        if teacher_logits is None:
            xs_t.append(teacher_fn(x).float().cpu())
        t = teacher_logits[n:n + x.shape[0]] if teacher_logits is not None else xs_t[-1]
        t_lp = torch.log_softmax(t.to(device).float(), dim=1)
        s_lp = torch.log_softmax(student_fn(x).float(), dim=1)
        kls.append(torch.sum(t_lp.exp() * (t_lp - s_lp), dim=1).cpu())
        n += x.shape[0]
        if n >= n_images:
            break
    if teacher_logits is None:
        teacher_logits = torch.cat(xs_t)
    return float(torch.cat(kls).mean().item()), teacher_logits


def imagenet_tf_kwargs(model):
    """DeiT is evaluated with bicubic resizing (its reference transform); everything else keeps the default."""
    if model in VIT_MODELS:
        from src.models.vit import eval_interpolation
        if eval_interpolation(model) != "bilinear":
            return {"interpolation": eval_interpolation(model)}
    return {}


def calib_tag(args, is_imagenet):
    """Cache-id / profile-key suffix of --calib_total (empty when off, so every default key is unchanged):
    _ct<N>cs<permutation seed>[ic<ImageNet pool size>]."""
    if not args.calib_total:
        return ""
    cs = args.seed if args.calib_seed is None else args.calib_seed
    return f"_ct{args.calib_total}cs{cs}" + (f"ic{args.imagenet_calib}" if is_imagenet else "")


def nested_calib_loaders(train_loader, val_loader, n, seed, is_imagenet, num_workers=0):
    """--calib_total: (train, val) loaders over the first n images of fixed per-seed permutations of the calibration
    pools, unshuffled, so a larger n is a superset and every component's first-k images are nested too.
    ImageNet: both loaders share the calibration subset, which get_imagenet(nested=True) already returns in
    permutation order. CIFAR / MLP: the augmented training split (stream [seed, 0]) and the held-out validation split
    (stream [seed, 1]) are permuted separately; the test set is never touched."""
    tr_ds, va_ds = train_loader.dataset, val_loader.dataset
    if is_imagenet:
        if len(va_ds) < n:
            raise ValueError(f"--calib_total {n} exceeds the {len(va_ds)}-image calibration subset (--imagenet_calib)")
        tr_idx = va_idx = list(range(n))
        tr_ds = va_ds
    else:
        if len(tr_ds) < n or len(va_ds) < n:
            raise ValueError(f"--calib_total {n}: pools have {len(tr_ds)} training / {len(va_ds)} validation images")
        tr_idx = np.random.default_rng([int(seed), 0]).permutation(len(tr_ds))[:n].tolist()
        va_idx = np.random.default_rng([int(seed), 1]).permutation(len(va_ds))[:n].tolist()
    kw = dict(num_workers=num_workers, pin_memory=is_imagenet, persistent_workers=is_imagenet and num_workers > 0)
    return (DataLoader(Subset(tr_ds, tr_idx), batch_size=train_loader.batch_size, shuffle=False, **kw),
            DataLoader(Subset(va_ds, va_idx), batch_size=val_loader.batch_size, shuffle=False, **kw))


def load_data(args, batch_size):
    if args.dataset == "imagenet":
        from src.utils.DataLoader import get_imagenet, get_fake_imagenet
        if args.synthetic_data:
            return get_fake_imagenet(batch_size=batch_size, seed=args.seed)
        nested = args.calib_total > 0
        return get_imagenet(args.imagenet_root, calib_samples=args.imagenet_calib,
                            seed=args.calib_seed if (nested and args.calib_seed is not None) else args.seed,
                            nested=nested,
                            batch_size=batch_size, eval_batch_size=args.eval_batch_size or 256,
                            num_workers=args.num_workers, fmt=args.imagenet_format,
                            train_pattern=args.imagenet_train_pattern, val_pattern=args.imagenet_val_pattern,
                            index_dir=os.path.join(args.cache_dir or os.environ.get("CMI_CACHE_DIR", "cache"),
                                                   "imagenet_index"),
                            stage_dir=args.imagenet_stage_dir, **imagenet_tf_kwargs(args.model))
    if args.synthetic_data:
        return get_synthetic_dataset(args.dataset, batch_size=batch_size, seed=0)
    return get_dataset(args.dataset, batch_size=batch_size, data_dir=args.data_dir, seed=0,
                       num_workers=args.num_workers)


class Timer:
    def __init__(self):
        self.t = {}

    @contextlib.contextmanager
    def __call__(self, key):
        t0 = time.time()
        yield
        self.t[key] = self.t.get(key, 0.0) + time.time() - t0


def run_suite(args):
    set_deterministic(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_mlp = args.model in MLP_MODELS
    is_imagenet = args.dataset == "imagenet"
    is_vit = args.model in VIT_MODELS
    if args.suite == "vit" and not (is_vit and args.budget_metric != "units"):
        raise ValueError("--suite vit needs a ViT/DeiT --model and --budget_metric mlp or flops")
    if args.budget_metric == "mlp" and not is_vit:
        raise ValueError("--budget_metric mlp is for vision transformers")
    # flops and mlp share everything except how a target becomes per-layer counts (plan_counts)
    flops = args.budget_metric in ("flops", "mlp")
    if args.targets is None:
        args.targets = ([20.0, 30.0, 40.0, 50.0, 60.0] if args.budget_metric == "mlp" else [30.0, 50.0, 70.0] if flops else
                        [5.0, 10.0, 20.0, 30.0, 50.0, 80.0] if is_mlp else [10.0, 20.0, 30.0, 50.0, 80.0])
    tag, ckpt, out_dir, cache_dir = resolve_paths(args)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    t0 = time.time()
    log = lambda *a: print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)
    amp_dtype = torch.float16 if (device.type == "cuda" and (args.amp or is_imagenet)) else None
    score_batch = args.score_batch or (1024 if is_imagenet else 2048)

    # Smoke mode shrinks every sample count so the whole pipeline runs in minutes
    S = (lambda full, small: small if args.smoke else full)
    if args.calib_seed is not None and not args.calib_total:
        raise ValueError("--calib_seed needs --calib_total")
    if args.calib_total < 0:
        raise ValueError("--calib_total must be >= 0")
    # --calib_total N: every calibration consumer takes min(its default, N) images (C = identity when off)
    C = (lambda n: min(n, args.calib_total) if args.calib_total else n)
    profile_samples = C(S(args.profile_samples, 16))
    calib_samples = C(S(args.calib_samples, 128))
    seq_samples = C(S(args.seq_samples, 64))
    sens_kwargs = dict(num_samples=64, recal_batches=2, keep_grid=(0.1, 0.3, 0.5, 1.0)) if args.smoke else {}
    da_samples = profile_samples if args.smoke else C(54000)
    side_samples = dict(taylor_samples=C(S(args.taylor_samples, 32)), hrank_samples=C(S(args.hrank_samples, 16)),
                        chip_samples=C(S(args.chip_samples, 8)))

    seed_all(0)
    batch_size = args.batch_size or (128 if is_imagenet else 32)
    train_loader, val_loader, test_loader, num_classes, in_dim, is_conv = load_data(args, batch_size)
    if args.calib_total:
        train_loader, val_loader = nested_calib_loaders(
            train_loader, val_loader, args.calib_total, args.seed if args.calib_seed is None else args.calib_seed,
            is_imagenet, num_workers=args.num_workers)
    sel_conv = is_conv and not is_vit  # ViT token activations are (B, C, T, 1): no conv-only selectors (BN, HRank, CHIP)
    if args.smoke and not args.synthetic_data:
        test_loader = DataLoader(Subset(test_loader.dataset, range(min(512, len(test_loader.dataset)))),
                                 batch_size=32, shuffle=False)
    elif args.eval_batch_size and not is_imagenet:
        test_loader = DataLoader(test_loader.dataset, batch_size=args.eval_batch_size, shuffle=False,
                                 num_workers=args.num_workers)

    seed_all(args.seed)
    if is_imagenet:
        model = build_model(args.model, num_classes=num_classes, pretrained=not args.random_teacher)
        ckpt_id = "random" if args.random_teacher else ("deit_fb" if args.model.startswith("deit") else "tv_IMAGENET1K_V1")
    else:
        model = build_model(args.model, num_classes=num_classes, in_dim=in_dim)
        if args.random_teacher:
            ckpt_id = f"random{args.seed}"
        else:
            if not os.path.exists(ckpt):
                raise FileNotFoundError(f"No teacher at {ckpt}; train one with experiments/train_teacher_cifar.py")
            model.load_state_dict(torch.load(ckpt, map_location="cpu"))
            ckpt_id = file_digest(ckpt)
    model = model.to(device).eval()
    # Every cache entry is keyed by model, dataset, seed and the checkpoint's content hash
    # (+ the --calib_total tag: different N / permutation seeds never share a cache entry; empty by default)
    cache_id = f"{tag}_{ckpt_id}" + ("_synthetic" if args.synthetic_data else "") + calib_tag(args, is_imagenet)

    input_shape = (in_dim,) if not is_conv else ((3, 224, 224) if is_imagenet else (3, 32, 32))
    cost = CostModel(model, input_shape)
    sizes = cost.sizes
    n_layers = len(sizes)
    prunable = set(BUD.prunable_layers(cost, args.budget_metric))

    timer = Timer()
    with timer("eval_teacher"):
        teacher_preds, labels = [], []
        with torch.no_grad():
            for x, y in test_loader:
                teacher_preds.append(model(x.to(device)).argmax(1).cpu())
                labels.append(y)
        teacher_preds, labels = torch.cat(teacher_preds), torch.cat(labels)
    teacher_acc = 100.0 * (teacher_preds == labels).sum().item() / len(labels)
    log(f"{tag}: teacher test acc {teacher_acc:.2f}% ({'random weights' if args.random_teacher else ckpt_id}); "
        f"{cost.full['macs']/1e6:.1f}M MACs, {cost.full['params']/1e6:.3f}M params, {len(prunable)}/{n_layers} prunable layers")

    json_path = os.path.join(out_dir, "suite.json")
    # Everything that changes the numbers; a resume is refused if any of it differs
    run_config = {"smoke": args.smoke, "model": args.model, "dataset": args.dataset, "seed": args.seed,
                  "suite": args.suite, "budget_metric": args.budget_metric,
                  "checkpoint": None if (args.random_teacher or is_imagenet) else os.path.abspath(ckpt),
                  "checkpoint_sha": ckpt_id, "synthetic_data": args.synthetic_data,
                  "profile_samples": profile_samples, "calib_samples": calib_samples, "targets": args.targets,
                  "causal_weight": args.causal_weight, "reserve_share": args.reserve_share, "ridge": args.ridge,
                  "bn_recal": args.bn_recal, "budget_objective": args.budget_objective, "allocator": args.allocator,
                  "side_samples": side_samples, "imagenet_calib": args.imagenet_calib if is_imagenet else None,
                  "finetune_epochs": args.finetune_epochs if args.suite == "finetune" else None,
                  "ft": [args.ft_lr, args.ft_optimizer, args.ft_budget] if args.suite == "finetune" else None,
                  "sens_kwargs": {k: list(v) if isinstance(v, tuple) else v for k, v in sens_kwargs.items()}}
    if args.seq_refit != "none":  # only recorded when used, so earlier result files still resume
        run_config["seq_refit"] = [args.seq_refit, args.seq_target, args.seq_ridge, seq_samples, args.seq_bn]
        if args.seq_head != "refit" or args.seq_cls_weight != 1.0 or args.seq_stream_weight != "div" \
                or args.seq_head_ridge is not None:  # appended only when used (resume, aggregate)
            run_config["seq_refit"] += [args.seq_head, args.seq_cls_weight]
        if args.seq_stream_weight != "div" or args.seq_head_ridge is not None:
            run_config["seq_refit"] += [args.seq_stream_weight, args.seq_head_ridge]
    if args.budget_floor != "none" or args.budget_min_keep > 0:  # recorded only when used (resume)
        run_config["budget_fix"] = [args.budget_floor, args.budget_min_keep]
    if args.profile_ref != "teacher":  # recorded only when used (resume, aggregate)
        args.fixed_data = True
        run_config["profile_ref"] = args.profile_ref
    recal_variant = args.profile_recal_data != "eval" or args.profile_recal_images > 0
    if recal_variant:
        if args.profile_ref != "bnrecal":
            raise ValueError("--profile_recal_data / --profile_recal_images need --profile_ref bnrecal")
        if is_imagenet and args.profile_recal_data == "train":
            raise ValueError("--profile_recal_data train is for CIFAR (ImageNet's calibration loaders share one transform)")
        prof_bs = val_loader.batch_size or 32
        n_recal_default = sens_kwargs.get("recal_batches", 10) * prof_bs
        n_recal = -(-(args.profile_recal_images or n_recal_default) // prof_bs) * prof_bs  # whole batches
        if args.calib_total:  # min(default, N), whole batches
            n_recal = min(n_recal, max(prof_bs, args.calib_total // prof_bs * prof_bs))
        run_config["profile_recal"] = [args.profile_recal_data, n_recal]  # recorded only when used (resume, aggregate)
    if args.fixed_data:
        run_config["fixed_data"] = True
    if args.calib_total:  # recorded only when used (resume, --sens_from, aggregate)
        run_config["calib_total"] = {"n": args.calib_total,
                                     "seed": args.seed if args.calib_seed is None else args.calib_seed,
                                     "imagenet_calib": args.imagenet_calib if is_imagenet else None, "nested": True}
    state = {"model": args.model, "dataset": args.dataset, "seed": args.seed, "suite": args.suite,
             "budget_metric": args.budget_metric, "teacher_acc": teacher_acc, "teacher_macs": cost.full["macs"],
             "teacher_params": cost.full["params"], "config": run_config, "results": [], "sensitivity": {},
             "timings": {}, "residual_policy": "coupled residual-stream layers never sliced; "
             + ("not pruned (block-internal only)" if flops else "masked, FLOPs counted in flops_pct")}
    if os.path.exists(json_path):
        prev = json.load(open(json_path))
        if prev.get("config") != run_config:
            raise RuntimeError(f"{json_path} was produced with a different configuration "
                               f"({prev.get('config')}); use a new --out_dir or delete it")
        for k in ("results", "sensitivity", "timings"):
            state[k] = prev.get(k, state[k])
        log(f"resuming: {len(state['results'])} results already in {json_path}")
    done = {(r["config"], r["target"]) for r in state["results"]}
    for src in args.sens_from or []:
        # The profile keys encode fold/share/weight/objective/ridge/BN/sample counts; the sequential refit never
        # enters the profile, so a paper run's profile is exactly what this run would compute.
        if not os.path.exists(src):
            log(f"--sens_from {src}: not found, profiling as usual")
            continue
        other = json.load(open(src)).get("config", {})
        same = all(other.get(k) == run_config.get(k) for k in ("checkpoint_sha", "smoke", "synthetic_data", "model",
                                                               "dataset", "seed", "budget_metric", "calib_total"))
        if not same:
            log(f"--sens_from {src}: different teacher/settings, ignored")
            continue
        n_new = 0
        src_state = json.load(open(src))
        # profile diagnostics (e.g. teacher_vs_ref_kl of --profile_ref bnrecal) travel with the reused profile
        for key, d in src_state.get("profile_diag", {}).items():
            state.setdefault("profile_diag", {}).setdefault(key, d)
        for key, prof in src_state.get("sensitivity", {}).items():
            have = state["sensitivity"].setdefault(key, {})
            for l, v in prof.items():
                if l not in have:
                    have[l] = v
                    n_new += 1
        if os.path.abspath(src) not in state.setdefault("sens_from", []):
            state["sens_from"].append(os.path.abspath(src))
        log(f"--sens_from {src}: reused {n_new} layer profiles")
    if args.latency and "teacher_latency_ms" not in state:
        state["teacher_latency_ms"] = {str(b): measure_latency(model, input_shape, b, device) for b in (1, 64)}

    def save():
        tmp = json_path + ".tmp"
        json.dump(state, open(tmp, "w"), indent=1)
        os.replace(tmp, json_path)

    def once(key, fn):
        """Run fn() once; its wall-clock time goes to state['timings'][key] (kept across resumes)."""
        t = time.time()
        out = fn()
        if key not in state["timings"]:
            state["timings"][key] = time.time() - t
        return out

    # ---- shared ingredients (lazy, cached) ----------------------------------------------------------
    score_layers = sorted(prunable) if flops else None
    causal_cache = {}

    def get_causal(n_prof=None):
        n_prof = n_prof or profile_samples
        if n_prof not in causal_cache:
            sfx = "_int" if score_layers is not None else ""
            mid = f"{cache_id}_p{n_prof}{sfx}"
            cpath = os.path.join(cache_dir, f"{mid}_causal_cache_fp32.pt")
            tpath = cpath + ".time.json"
            fresh = not os.path.exists(cpath)
            t = time.time()
            with timer("scores_causal"):
                res = compute_causal_fingerprints_and_scores(
                    model, val_loader, device, max_profile_samples=n_prof, cache_dir=cache_dir, model_id=mid,
                    score_layers=score_layers, max_batch=score_batch, amp_dtype=amp_dtype)
            if fresh:  # wall-clock of the scoring itself, kept next to the cache for later (resumed) runs
                json.dump({"time_s": time.time() - t, "device": str(device)}, open(tpath, "w"))
            if os.path.exists(tpath):
                state["timings"].setdefault(f"scores_causal_p{n_prof}", json.load(open(tpath))["time_s"])
            fps_, scores_, umap = res
            causal_cache[n_prof] = (np.asarray(fps_), np.asarray(scores_, dtype=np.float64), umap)
        return causal_cache[n_prof]

    stats_cache = {}

    def fresh(loader):
        """--fixed_data: the next pass over `loader` starts from its initial shuffle seed and a fixed global RNG."""
        seed_all(0)
        if args.fixed_data and getattr(loader, "generator", None) is not None:
            loader.generator.manual_seed(loader.generator.initial_seed())

    def loader_seed(loader):
        g = getattr(loader, "generator", None)
        return int(g.initial_seed()) if g is not None else 0

    def get_act_stats(n_cal=None):
        n_cal = n_cal or calib_samples
        if n_cal not in stats_cache:
            fresh(train_loader)
            stats_cache[n_cal] = once(f"act_stats_c{n_cal}", lambda: CR.collect_activation_stats(
                model, train_loader, device, max_samples=n_cal))
        return stats_cache[n_cal]

    def get_fingerprint_time():
        if "fingerprints" not in state["timings"]:
            from src.utils.CMI_Method import compute_activation_fingerprints
            t = time.time()
            compute_activation_fingerprints(model, val_loader, device, max_samples=profile_samples)
            state["timings"]["fingerprints"] = time.time() - t

    method_scores = {}

    def get_scores(method):
        if method not in method_scores:
            if method == "causal":
                method_scores[method] = get_causal()[1]
            else:
                path = os.path.join(cache_dir, f"{cache_id}_{method}_{side_samples.get(method + '_samples', '')}"
                                    f"_c{calib_samples}{'_int' if score_layers else ''}_scores.npy")
                tkey = f"score_{method}"
                if os.path.exists(path):
                    method_scores[method] = np.load(path)
                else:
                    ctx = dict(device=device, val_loader=val_loader, sizes=sizes, seed=args.seed,
                               layers=set(score_layers) if score_layers else None, **side_samples)
                    if method in ("actvar", "actenergy", "id", "thinet"):
                        ctx["act_stats"] = get_act_stats()
                    seed_all(0)
                    t = time.time()
                    sc = SEL.compute_scores(method, model, ctx)
                    state["timings"][tkey] = time.time() - t
                    np.save(path, sc)
                    method_scores[method] = sc
        return method_scores[method]

    def get_sensitivity(fold, share, w=None, objective=None, ridge=None, bn=None, n_prof=None, n_cal=None,
                        layers=None):
        w = args.causal_weight if w is None else w
        objective = objective or args.budget_objective
        ridge = args.ridge if ridge is None else ridge
        bn = bn or args.bn_recal
        n_prof, n_cal = n_prof or profile_samples, n_cal or calib_samples
        key = f"{fold}_s{share}_w{w}_{objective}_r{ridge}_bn{bn}_p{n_prof}_c{n_cal}"
        # profiles of the other modes never mix with the paper's under --sens_from
        key += "_refbnrecal" if args.profile_ref == "bnrecal" else ("_fixed" if args.fixed_data else "")
        if recal_variant:
            key += f"_rc{args.profile_recal_data}{n_recal}"
        key += calib_tag(args, is_imagenet)  # --calib_total only (empty by default)
        want = sorted(layers if layers is not None else (prunable if flops else range(n_layers)))
        have = state["sensitivity"].get(key, {})
        missing = [l for l in want if str(l) not in have]
        if missing:
            log(f"profiling layer sensitivity {key} ({len(missing)} layers)...")
            fps, scores, umap = get_causal(n_prof)
            stats = get_act_stats(n_cal) if fold == "lsq" else None
            seed_all(0)
            t = time.time()
            unified = args.profile_ref == "bnrecal"
            diag = {}
            prof_loader, prof_kw = (val_loader if unified else train_loader), dict(sens_kwargs)
            if recal_variant and args.calib_total:
                prof_loader, n_rc, n_kl = bnrecal_profile_loader(
                    train_loader, val_loader, n_recal_default, n_recal, args.profile_recal_data,
                    sens_kwargs.get("num_samples", 512), loader_seed(train_loader), num_workers=args.num_workers,
                    nested=True)
                prof_kw["recal_batches"], prof_kw["num_samples"] = -(-n_rc // prof_bs), n_kl
            elif recal_variant:
                prof_loader = bnrecal_profile_loader(train_loader, val_loader, n_recal_default, n_recal,
                                                     args.profile_recal_data, sens_kwargs.get("num_samples", 512),
                                                     loader_seed(train_loader), num_workers=args.num_workers)
                prof_kw["recal_batches"] = n_recal // prof_bs
            with quiet():
                # bnrecal: eval-transform images (validation loader; on ImageNet the unshuffled calibration subset)
                prof = CR.profile_layer_sensitivity(model, fps, scores, umap, prof_loader,
                                                    device, reserve_share=share, causal_weight=w, fold_mode=fold,
                                                    act_stats=stats, layers=set(missing), objective=objective,
                                                    ridge=ridge, bn_mode=bn, reference=args.profile_ref,
                                                    data_seed=loader_seed(train_loader) if args.fixed_data else None,
                                                    diag=diag,
                                                    **prof_kw)
            if diag:
                state.setdefault("profile_diag", {})[key] = diag
            state["timings"][f"sens_{key}"] = state["timings"].get(f"sens_{key}", 0.0) + time.time() - t
            have = dict(have)
            have.update({str(l): {str(r): v for r, v in c.items()} for l, c in prof.items()})
            state["sensitivity"][key] = have
            save()
        return {int(l): {float(r): v for r, v in c.items()} for l, c in have.items() if int(l) in want}

    seq_x = {}

    def get_seq_x():
        if "x" not in seq_x:
            fresh(train_loader)
            xs, n = [], 0
            for x, _ in train_loader:
                xs.append(x)
                n += x.shape[0]
                if n >= seq_samples:
                    break
            seq_x["x"] = torch.cat(xs)[:seq_samples].to(device)
        return seq_x["x"]

    def seq_refit(sub, kept):
        if args.seq_refit == "none":
            return
        mask = mask_from_kept(kept, sizes, device=device)
        if is_vit:
            from src.utils.vit_prune import vit_sequential_refit
            vit_sequential_refit(sub, model, mask, get_seq_x(), kept, scope=args.seq_refit, target=args.seq_target,
                                 ridge=args.seq_ridge, offload=args.seq_offload, classifier=args.seq_head == "refit",
                                 cls_weight=args.seq_cls_weight, head_ridge=args.seq_head_ridge)
            return
        from src.utils.seqlsq import sequential_refit
        sequential_refit(sub, model, mask, get_seq_x(), kept, scope=args.seq_refit, target=args.seq_target,
                         ridge=args.seq_ridge, stream_weight=args.seq_stream_weight)

    da_acts = {}

    def get_da_acts():
        """DeepAbstract activations stacked to (total units, samples), same cache file as the units-mode baseline."""
        if "a" not in da_acts:
            from src.utils.DeepAbstractBaseline import deepabstract_activations
            seed_all(0)
            t = time.time()
            with quiet():
                acts = deepabstract_activations(model, val_loader, device, da_samples,
                                                os.path.join(cache_dir, f"{cache_id}_n{da_samples}_deepabstract_activations.pt"))
            state["timings"].setdefault("score_deepabstract", time.time() - t)
            da_acts["a"] = np.concatenate([np.asarray(a, dtype=np.float64) for a in acts], axis=0)
            assert da_acts["a"].shape[0] == sum(sizes), (da_acts["a"].shape, sum(sizes))
        return da_acts["a"]

    # ---- pipeline pieces --------------------------------------------------------------------------------
    dvbp_cache = {}

    def dvbp_score(p, n_cal=None):
        """DVBP hybrid denoised-variance scores for pruning ratio p (eigendecompositions cached)."""
        from src.utils.vit_prune import dvbp_scores
        n_cal = n_cal or calib_samples
        t = time.time()
        n_img = min(n_cal, len(train_loader.dataset))  # MP aspect ratio d / N uses the number of images
        sc = dvbp_scores(get_act_stats(n_cal), sizes, prunable, n_img, p, cache=dvbp_cache.setdefault(n_cal, {}))
        state["timings"].setdefault("score_dvbp", time.time() - t)
        return sc

    def prune_ratio(target):
        """Fraction of the prunable units removed at a target (exact for mlp; FLOPs: via the uniform plan)."""
        if args.budget_metric == "mlp":
            return target / 100.0
        c = BUD.uniform_counts(cost, args.budget_metric, target)
        return 1.0 - sum(c.values()) / sum(sizes[l] for l in c)

    def global_scores(sel, target):
        if sel == "dvbp":
            return dvbp_score(prune_ratio(target))
        if sel == "random":
            return SEL.random_scores(sum(sizes), (args.seed, int(round(10 * (target or 0)))))
        return get_scores(sel)

    def plan_counts(budget, target, sens=None, allocator=None, sel=None):
        allocator = allocator or args.allocator
        if budget == "global":
            from src.utils.vit_prune import global_counts
            if args.budget_metric == "units":
                raise ValueError("the global budget needs --budget_metric flops or mlp")
            return global_counts(global_scores(sel, target), sizes, prunable, args.budget_metric, target, cost)
        if args.budget_metric == "mlp":
            from src.utils.vit_prune import mlp_counts
            return mlp_counts(cost, prunable, target, budget, sens, allocator,
                              floor=None if args.budget_floor == "none" else args.budget_floor,
                              min_keep=args.budget_min_keep)
        if budget == "uniform":
            return BUD.uniform_counts(cost, args.budget_metric, target)
        fn = BUD.dp_counts if allocator == "dp" else BUD.greedy_counts
        return fn(cost, args.budget_metric, target, sens,
                  floor=None if args.budget_floor == "none" else args.budget_floor, min_keep=args.budget_min_keep)

    def fill_to_counts(kept, counts, fallback):
        """Top up selections that returned fewer than k units (empty clusters, dead units) by `fallback` score."""
        off = 0
        for l, n in enumerate(sizes):
            k = counts.get(l, n)
            if len(kept[l]) < k:
                extra = [u for u in np.argsort(-fallback[off:off + n], kind="stable") if u not in set(kept[l])]
                kept[l] = sorted(kept[l] + [int(u) for u in extra[:k - len(kept[l])]])
            off += n
        return kept

    def select(sel, counts, share=1.0, w=None, n_prof=None, target=None):
        """-> ({layer: kept local indices}, cluster map for the fold)."""
        w = args.causal_weight if w is None else w
        fps, scores, umap = get_causal(n_prof) if sel in ("causal", "kmeans") else (None, None, None)
        if sel == "causal" and share < 1.0:
            groups = CR.layer_unit_groups(umap)
            n_res = {l: (min(counts[l], max(1, int(round(share * counts[l])))) if share > 0 else 0)
                     for l in counts}
            reserved = CR.select_layer_reserves(scores, groups, {l: n_res.get(l, len(g)) for l, g in groups.items()})
            bg = {l: counts[l] - n_res[l] for l in counts}
            _, cmap = CR.cluster_background_units(fps, scores, umap, reserved, causal_weight=w, target_counts=bg)
            kept = {l: (sorted(m for m, _ in cmap[l]) if l in counts else list(range(n))) for l, n in enumerate(sizes)}
            kept = fill_to_counts(kept, counts, scores)
            cmap = {l: cmap[l] for l in counts}
            for l in counts:  # top-ups become singleton clusters
                have = {m for m, _ in cmap[l]}
                cmap[l] = cmap[l] + [(u, [u]) for u in kept[l] if u not in have]
            return kept, cmap
        if sel == "kmeans":
            kept = SEL.kmeans_per_layer(fps, sizes, counts)
            kept = fill_to_counts(kept, counts, scores)
        elif sel == DA_FLOPS_METHOD:
            # DeepAbstract's clustering (KMeans, random_state 42, n_init 5, keep the member nearest each centroid)
            # on its cached mean-pooled validation activations; empty clusters are topped up by activation energy
            acts = get_da_acts()
            kept = SEL.kmeans_per_layer(acts, sizes, counts)
            kept = fill_to_counts(kept, counts, (acts ** 2).mean(axis=1))
        elif sel == "random":
            rs = SEL.random_scores(sum(sizes), (args.seed, int(round(10 * (target or 0)))))
            kept = SEL.topk_per_layer(rs, sizes, counts)
        elif sel == "dvbp":  # hybrid weight p = the plan's actual pruning ratio
            p = 1.0 - sum(counts.values()) / sum(sizes[l] for l in counts)
            kept = SEL.topk_per_layer(dvbp_score(p), sizes, counts)
        else:
            kept = SEL.topk_per_layer(get_scores(sel), sizes, counts)
        return kept, {l: [(u, [u]) for u in kept[l]] for l in counts}

    jkl_teacher = {}  # --joint_kl_images: teacher logits of the KL images, computed once

    def finish(sub, kept, tm, bn=None, ft=False):
        """BN recalibration on the masked model, physical slicing, evaluation, cost accounting."""
        bn = bn or args.bn_recal
        mask = mask_from_kept(kept, sizes, device=device)
        with tm("recal"):
            CR.recalibrate_batchnorm(sub, val_loader, mask, device, mode=bn)
        sliced, sl = slice_model(sub, kept)
        rmask = reduce_mask(mask, sizes, sl, kept)
        out = {}
        with tm("eval"):
            with torch.no_grad():
                preds = []
                for i, (x, _) in enumerate(test_loader):
                    x = x.to(device)
                    p_s = sliced.forward_with_mask(x, rmask)
                    if i == 0:  # the sliced model must compute what the masked model computes
                        out["slice_err"] = float((p_s - sub.forward_with_mask(x, mask)).abs().max().item())
                    preds.append(p_s.argmax(1).cpu())
                preds = torch.cat(preds)
        out["zs_acc"] = 100.0 * (preds == labels).sum().item() / len(labels)
        out["zs_agr"] = 100.0 * (preds == teacher_preds).sum().item() / len(labels)
        keeps = [len(kept[l]) for l in range(n_layers)]
        out.update(cost.report(keeps))
        out.update(pct_kept=100.0 * sum(keeps) / sum(sizes), sliced=bool(sl), n_sliced_layers=len(sl),
                   masked_coupled_units=int(sum(sizes[l] - keeps[l] for l in range(n_layers) if l not in sl and keeps[l] < sizes[l])))
        if args.joint_kl_images > 0:  # opt-in: joint pruned-model KL vs the teacher on calibration images
            with tm("joint_kl"):
                out["kl_vs_teacher"], jkl_teacher["t"] = joint_kl(
                    lambda x: sliced.forward_with_mask(x, rmask), val_loader, args.joint_kl_images, device,
                    teacher_logits=jkl_teacher.get("t"), teacher_fn=model)
            out["kl_images"] = int(min(args.joint_kl_images, jkl_teacher["t"].shape[0]))
        if args.latency:
            out["latency_ms"] = {str(b): measure_latency(sliced, input_shape, b, device) for b in (1, 64)}
        return out, sliced, rmask

    def record(config, target, res, **extra):
        # A correct prediction that disagrees with the teacher implies the teacher is wrong
        sane = res["zs_acc"] - res["zs_agr"] <= 100.0 - teacher_acc + 1e-6
        if not sane:
            log(f"WARNING: inconsistent acc/agreement for {config} @ {target}: {res}")
        row = {"config": config, "target": target, "budget_metric": args.budget_metric, "sane": sane}
        row.update(res)
        row.update(extra)
        state["results"].append(row)
        done.add((config, target))
        save()
        log(f"{config:44s} {target:5.1f} -> acc {res['zs_acc']:5.2f} agr {res['zs_agr']:5.2f} | "
            f"kept {res.get('pct_kept', float('nan')):5.1f}% FLOPs {res.get('flops_pct', float('nan')):5.1f}% "
            f"params {res.get('params_pct', float('nan')):5.1f}%" + (f" | ft {row['ft_acc']:5.2f}" if "ft_acc" in row else ""))

    def run_generic(name, target, sel, fold, budget, share=1.0, w=None, n_prof=None, n_cal=None, ridge=None,
                    bn=None, objective=None, allocator=None, meta=None, finetune=0):
        if (name, target) in done:
            return
        tm = Timer()
        seed_all(0)
        sens = None
        if budget == "sens":
            with tm("budget"):
                # our sensitivity budget: profiled with our own selection (top-score s=1 unless share given)
                sens = get_sensitivity("lsq" if fold in ("none", "meanshift") else fold,
                                       share if sel == "causal" else 1.0, w=w,
                                       objective=objective, ridge=ridge, bn=bn, n_prof=n_prof, n_cal=n_cal)
        counts = plan_counts(budget, target, sens, allocator, sel=sel)
        with tm("select"):
            kept, cmap = select(sel, counts, share=share, w=w, n_prof=n_prof, target=target)
        if args.dump_kept:  # opt-in diagnostics; rows run in this process only
            dk = json.load(open(args.dump_kept)) if os.path.exists(args.dump_kept) else {}
            dk[f"{name}|{target:g}"] = {str(l): [int(u) for u in v] for l, v in kept.items()}
            json.dump(dk, open(args.dump_kept, "w"))
        with tm("repair"):
            stats = get_act_stats(n_cal) if fold in ("lsq", "meanshift") else None
            if fold == "meanshift":  # VBP: dropped units replaced by their mean, folded into the consumer bias
                from src.utils.vit_prune import build_mean_shift_model
                sub = build_mean_shift_model(model, cmap, stats, device)
            else:
                sub = CR.build_restructured_model(model, cmap, fold, stats, device,
                                                  ridge=args.ridge if ridge is None else ridge)
        if args.seq_refit != "none":
            get_seq_x()  # loading the refit images is not refit time
            with tm("seq"):  # separate from "repair" (rows written before this change have it inside "repair")
                seq_refit(sub, kept)
        if args.seq_refit != "none" and bn is None:
            bn = args.seq_bn
        res, sliced, rmask = finish(sub, kept, tm, bn=bn)
        extra = dict(method=sel, budget=budget, repair=fold, share=share, timings=dict(tm.t), **(meta or {}))
        if args.seq_refit != "none":
            extra["seq_refit"] = run_config["seq_refit"]
        if finetune > 0:
            t = time.time()
            with quiet():
                ft = fine_tune_submodel(sliced, model, train_loader, test_loader, device, mask_vector=rmask,
                                        ft_epochs=finetune, lr=args.ft_lr, optimizer_name=args.ft_optimizer,
                                        weight_decay=5e-4 if args.ft_optimizer == "sgd" else 0.0, cosine=True,
                                        max_batches=4 if args.smoke else None)
            extra.update(ft_acc=ft["ft_acc"], ft_agr=ft["ft_agreement"], ft_epochs=finetune)
            extra["timings"]["finetune"] = time.time() - t
        record(name, target, res, **extra)

    # ---- suites -----------------------------------------------------------------------------------------
    if args.suite == "main" and not flops:
        fps, scores, unit_map = get_causal()
        get_fingerprint_time()
        n_units = len(scores)
        log(f"{n_units} units in {n_layers} layers")
        for target in args.targets:
            if ("DeepAbstract", target) in done:
                continue
            seed_all(0)
            t = time.time()
            with quiet():
                da = run_deepabstract_baseline(model, val_loader, test_loader, reduction_rate=1.0 - target / 100.0,
                                               device=device, model_id=f"{cache_id}_n{da_samples}", cache_dir=cache_dir,
                                               ft_epochs=0, num_calibration_samples=da_samples)
            keeps = [max(1, int(round(n * target / 100.0))) for n in sizes]
            res = {"zs_acc": da["zs_acc"], "zs_agr": da["zs_agreement"],
                   "pct_kept": 100.0 * da["kept_units"] / da["total_units"], "sliced": False}
            res.update(cost.report(keeps))
            record("DeepAbstract", target, res, method="deepabstract", budget="uniform", repair="da-fold",
                   timings={"total": time.time() - t})
        for name, fold, use_budget, share in CONFIGS:
            todo = [t for t in args.targets if (name, t) not in done]
            if not todo:
                continue
            stats = get_act_stats() if fold == "lsq" else None
            sens = None
            if use_budget:
                sens = get_sensitivity(fold, share, w=0.5, objective="kl", ridge=1e-3, bn="full",
                                       layers=range(n_layers))
            for target in todo:
                tm = Timer()
                seed_all(0)
                reserve = share * target
                bg_rr = 1.0 - (target - reserve) / (100.0 - reserve) if share < 1.0 else 1.0
                with tm("select_repair"), quiet():
                    sub, kept_units, _, _ = CR.perform_causal_restructuring(
                        teacher_model=model, val_loader=val_loader, test_loader=test_loader,
                        top_n_pct=reserve, reduction_rate=bg_rr, causal_weight=0.5, device=device,
                        all_fps=fps, ablation_scores=scores, unit_map=unit_map, fold_mode=fold,
                        budget_mode="sensitivity" if use_budget else "uniform", calib_loader=train_loader,
                        act_stats=stats, layer_sensitivity=sens, evaluate=False)
                res, _, _ = finish(sub, kept_by_layer(kept_units, unit_map, n_layers), tm, bn="full")
                record(name, target, res, method="causal", budget="sens" if use_budget else "uniform", repair=fold,
                       share=share, timings=dict(tm.t))
        for mode in CONTROLS:
            for target in args.targets:
                run_generic(CONTROL_NAMES[mode], target, "causal" if mode == "topscore" else mode, "lsq", "uniform")

    elif args.suite == "main":
        get_fingerprint_time()
        for cfg in [c for c in MAIN_FLOPS if args.main_configs is None or c["id"] in args.main_configs]:
            for target in args.targets:
                run_generic(cfg["name"], target, cfg["sel"], cfg["fold"], cfg["budget"], share=cfg.get("share", 1.0))

    elif args.suite == "vit":
        get_fingerprint_time()
        for cfg in [c for c in VIT_CONFIGS if args.vit_configs is None or c["id"] in args.vit_configs]:
            for target in args.targets:
                run_generic(cfg["name"], target, cfg["sel"], cfg["fold"], cfg["budget"], meta={"vit_config": cfg["id"]})

    elif args.suite == "baselines":
        # FLOPs-budget DeepAbstract joins the default list only for sequential-refit runs, so the paper's
        # baselines (default --seq_refit none) are unchanged; --methods deepabstract adds it explicitly
        default = BASELINE_METHODS + ([DA_FLOPS_METHOD] if flops and sel_conv and args.seq_refit != "none" else [])
        methods = [m for m in (args.methods or default) if SEL.applicable(m, sel_conv)
                   and (m != DA_FLOPS_METHOD or (flops and sel_conv))]
        if not flops and (args.methods is None or "deepabstract" in args.methods):
            for target in args.targets:
                if ("DeepAbstract", target) in done:
                    continue
                seed_all(0)
                with quiet():
                    da = run_deepabstract_baseline(model, val_loader, test_loader, reduction_rate=1.0 - target / 100.0,
                                                   device=device, model_id=f"{cache_id}_n{da_samples}",
                                                   cache_dir=cache_dir, ft_epochs=0, num_calibration_samples=da_samples)
                res = {"zs_acc": da["zs_acc"], "zs_agr": da["zs_agreement"],
                       "pct_kept": 100.0 * da["kept_units"] / da["total_units"], "sliced": False}
                res.update(cost.report([max(1, int(round(n * target / 100.0))) for n in sizes]))
                record("DeepAbstract", target, res, method="deepabstract", budget="uniform", repair="da-fold")
        for m in methods:
            for budget in args.budgets:
                for repair in args.repairs:
                    for target in args.targets:
                        name = (f"{SEL.DISPLAY.get(m, m)} + "
                                f"{ {'lsq': 'LSQ', 'meanshift': 'mean-shift'}.get(repair, 'mask')} "
                                f"({ {'sens': 'budget', 'global': 'global'}.get(budget, 'uniform')})")
                        run_generic(name, target, m, repair, budget, share=1.0)

    elif args.suite == "ablations":
        base = dict(sel="causal", fold="lsq", budget="sens", share=args.reserve_share)
        factors = args.ablations or list(ABLATION_GRID)
        for factor in factors:
            for v in ABLATION_GRID[factor]:
                kw = dict(base)
                if factor == "causal_weight":
                    kw.update(share=min(args.reserve_share, 0.3), w=v)  # w only matters for the clustered share
                elif factor == "reserve_share":
                    kw.update(share=v)
                elif factor == "profile_samples":
                    kw.update(n_prof=S(v, min(v, 32)))
                elif factor == "calib_samples":
                    kw.update(n_cal=S(v, min(v, 256)))
                elif factor == "ridge":
                    kw.update(ridge=v)
                elif factor == "bn_recal":
                    kw.update(bn=v)
                elif factor == "fold":
                    kw.update(fold=v)
                elif factor == "objective":
                    kw.update(objective=v)
                elif factor == "allocator":
                    kw.update(allocator=v)
                for target in args.targets:
                    run_generic(f"abl:{factor}={v}", target, "causal",
                                kw["fold"], kw["budget"], share=kw["share"], w=kw.get("w"), n_prof=kw.get("n_prof"),
                                n_cal=kw.get("n_cal"), ridge=kw.get("ridge"), bn=kw.get("bn"),
                                objective=kw.get("objective"), allocator=kw.get("allocator"),
                                meta={"factor": factor, "value": v})

    elif args.suite == "finetune":
        if args.finetune_epochs <= 0:
            raise ValueError("--suite finetune needs --finetune_epochs > 0")
        for m in [m for m in args.ft_methods if SEL.applicable(m, sel_conv)]:
            for target in args.targets:
                name = f"{SEL.DISPLAY.get(m, m)} + LSQ ({'budget' if args.ft_budget == 'sens' else 'uniform'}) + KD{args.finetune_epochs}"
                if m == "causal" and args.ft_budget == "sens":
                    name = f"{OURS} + KD{args.finetune_epochs}"
                run_generic(name, target, m, "lsq", args.ft_budget, share=1.0, finetune=args.finetune_epochs)

    state["timings"].update({f"total_{k}": v for k, v in timer.t.items()})
    save()
    if not args.no_report:
        write_report(state, out_dir, args.model, args.dataset)
    log(f"done; results in {out_dir}")
    return state


def write_report(state, out_dir, model_name, dataset="cifar10"):
    """Per-run markdown table (+ a quick plot); publication tables/plots come from aggregate_results.py."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    title = DISPLAY_NAMES.get(model_name, model_name)
    ds_title = DATASET_NAMES.get(dataset, dataset)
    rows = state["results"]
    flops = state.get("budget_metric") == "flops"
    xkey = "flops_pct" if flops else "target"
    xlabel = "FLOPs kept (%)" if flops else "Units kept (%)"

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axhline(state["teacher_acc"], color="#8a8984", lw=1.2, ls="--")
    for cfg in dict.fromkeys(r["config"] for r in rows):
        rs = sorted([r for r in rows if r["config"] == cfg], key=lambda r: r[xkey])
        ax.plot([r[xkey] for r in rs], [r["zs_acc"] for r in rs], marker="o", lw=1.5, ms=4, label=cfg)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Zero-shot test accuracy (%)")
    ax.legend(fontsize=6, ncol=2)
    ax.set_title(f"{title} / {ds_title} seed {state['seed']} ({state.get('suite', 'main')}, {state.get('budget_metric', 'units')})")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{model_name}_{state.get('suite', 'main')}.png"), dpi=140)
    plt.close(fig)

    targets = sorted({r["target"] for r in rows})
    unit = "% FLOPs reduction" if flops else "% units kept"
    lines = [f"# {title} / {ds_title}, seed {state['seed']} (teacher acc {state['teacher_acc']:.2f}%)", "",
             f"Zero-shot accuracy / agreement (%) [FLOPs kept %]; columns: {unit}.", "",
             "| Config | " + " | ".join(f"{t:g}" for t in targets) + " |", "|---|" + "---|" * len(targets)]
    for cfg in dict.fromkeys(r["config"] for r in rows):
        cells = {}
        for r in rows:
            if r["config"] == cfg:
                c = f"{r['zs_acc']:.1f} / {r['zs_agr']:.1f} [{r.get('flops_pct', float('nan')):.0f}]"
                if "ft_acc" in r:
                    c += f" ft {r['ft_acc']:.1f}"
                cells[r["target"]] = c
        lines.append(f"| {cfg} | " + " | ".join(cells.get(t, "") for t in targets) + " |")
    open(os.path.join(out_dir, f"{model_name}_{state.get('suite', 'main')}_results.md"), "w",
         encoding="utf-8").write("\n".join(lines) + "\n")


def main(argv=None):
    run_suite(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
