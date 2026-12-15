#!/bin/bash
# AI.Panther settings for hpc/submit_all.sh, hpc/run_array.sbatch and hpc/prefetch_weights.sh.
# Edit the variables here only. Values marked CONFIRMED were checked on the login node on 2026-12-01
# (sinfo, sacctmgr, scontrol show config, module help, compute-node curl); see hpc/README.md section 0.

# --- where things are -------------------------------------------------------------------------------
PROJECT_DIR=${PROJECT_DIR:-$HOME/suave101/CausualMechanisticInterpretability}
export AIP_DATASETS=${AIP_DATASETS:-/shared/datasets}   # CONFIRMED: set in every shell, no module load needed
# Scratch (Lustre, no backup, files purged 60 days after last modification). Home is 100 GB.
SCRATCH=${SCRATCH:-/shared/scratch/$USER/cmi}
export TORCH_HOME=${TORCH_HOME:-$SCRATCH/torch_home}        # torchvision weights (fill with prefetch_weights.sh)
export CMI_CACHE_DIR=${CMI_CACHE_DIR:-$SCRATCH/cache}       # causal scores, baseline scores, ImageNet shard indexes
export UV_CACHE_DIR=${UV_CACHE_DIR:-$SCRATCH/uv_cache}
# Compute nodes DO reach the internet (CONFIRMED: PyPI returned 200 from gpu2), but jobs still run the prebuilt
# .venv and never resolve packages, so a lockfile change can't silently alter a running array.
export UV_OFFLINE=1

# Datasets (CONFIRMED): $AIP_DATASETS/cifar-10/cifar-10-batches-py and, via `module load datasets/cifar-100`,
# CIFAR100_ROOT=/shared/datasets/cifar-100 (CIFAR100_DATA points at its cifar-100-python/ subdir). The loaders
# take $CIFAR10_ROOT/$CIFAR100_ROOT, then *_DATA (either the root or the batches dir), then $AIP_DATASETS.
DATASET_MODULES=${DATASET_MODULES:-"datasets/cifar-10 datasets/cifar-100"}
# ImageNet-1k: gated (group ad-idm-ai-panther-datasets-imagenet; ticket required), stored as archives/tar
# shards that must NOT be extracted onto /shared. Layout UNCONFIRMED until access: read
# /shared/datasets/imagenet-1k/README, then set the format and shard globs (relative to IMAGENET_ROOT).
# hpc/imagenet_probe.sh (or hpc/imagenet_repack.sbatch) writes them to hpc/imagenet_layout.env, sourced here
# when present (it only fills variables that are still unset, so an explicit export still wins). Absent = no change.
_CFG_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" 2>/dev/null && pwd)
# shellcheck source=/dev/null
[ -n "$_CFG_DIR" ] && [ -f "$_CFG_DIR/imagenet_layout.env" ] && source "$_CFG_DIR/imagenet_layout.env"
export IMAGENET_ROOT=${IMAGENET_ROOT:-$AIP_DATASETS/imagenet-1k}
export IMAGENET_FORMAT=${IMAGENET_FORMAT:-auto}             # auto | folder (train/ val/ class dirs) | wds (tar shards)
export IMAGENET_TRAIN_PATTERN=${IMAGENET_TRAIN_PATTERN:-}   # e.g. "train/*.tar"; empty = try common names
export IMAGENET_VAL_PATTERN=${IMAGENET_VAL_PATTERN:-}       # e.g. "val/*.tar"
IMAGENET_MODULES=${IMAGENET_MODULES:-"datasets/imagenet-1k"}
# Optional copy of the shards a job reads to node-local storage. /localscratch exists only on h200/h200_mig
# nodes; on gpu1/gpu2 use $TMPDIR (if the site sets it to local disk) or leave empty to read from /shared.
IMAGENET_STAGE=${IMAGENET_STAGE:-}                          # "" | tmpdir | localscratch

# --- Slurm account ----------------------------------------------------------------------------------
# CONFIRMED partitions (sinfo, 2026-12-01), all 7-day max:
#   gpu1      4 nodes  4x A100-SXM4-40GB  96 CPUs  515000 MB
#   gpu2      4 nodes  4x A100-PCI-40GB   48 CPUs  257000 MB
#   h200      2 nodes  8x H200           128 CPUs 3095000 MB
#   h200_mig  2 nodes 24x H200-2g.35gb   128 CPUs 3095000 MB
# PARTITION may list several (e.g. "gpu2,gpu1": 32 A100-40GB, starts on whichever frees first); with more
# than one partition submit_all.sh drops the gres type, because the type names differ between partitions.
PARTITION=${PARTITION:-gpu2}
GPU_TYPE=${GPU_TYPE-A100-PCI-40GB}          # gres type for a single partition; "" = any
GPUS_PER_TASK=${GPUS_PER_TASK:-1}
ACCOUNT=${ACCOUNT:-}                         # CONFIRMED not needed: your only association is account "default"
QOS=${QOS:-}                                 # CONFIRMED not needed: QOS "normal" is the default
MAIL=${MAIL-adoyle2025@my.fit.edu}          # END/FAIL notifications (delivery still unverified); "" = none
NODELIST=${NODELIST:-}                       # e.g. gpu07; empty = any node in the partition
# Array tasks running at once per phase. CONFIRMED: no MaxJobs/MaxSubmit/MaxTRES on your association, so this
# throttle is only courtesy to other users. 8 = half of gpu2's 16 GPUs.
MAX_PARALLEL=${MAX_PARALLEL:-8}
MAX_ARRAY_SIZE=1001                          # CONFIRMED (scontrol): array indices must be < 1001
# Requeue on time limit. CONFIRMED allowed: JobRequeue=1 and PreemptMode=OFF (jobs are never preempted, so a
# requeue only happens at our own time limit). Set to 0 to submit without --requeue/--signal.
USE_REQUEUE=${USE_REQUEUE:-1}

# --- software ---------------------------------------------------------------------------------------
MODULES=${MODULES:-}        # extra modules; none needed (the cu124 torch wheel ships its CUDA runtime)
# The prebuilt venv (run `uv sync` on the login node first). Called directly, so no uv on compute nodes.
PY=${PY:-"$PROJECT_DIR/.venv/bin/python"}

# --- per-phase resources (TIME as D-HH:MM:SS or HH:MM:SS; always set: the GPU partitions default to 1 day)
# gpu2 nodes have 48 CPUs / 257000 MB for 4 GPUs (CONFIRMED): 12 CPUs + 60G per 1-GPU task lets 4 share a node
# (4 x 60G = 245760 MB). run_array.sbatch sets --num_workers to (allocated CPUs - 1) at run time.
TIME_teachers=${TIME_teachers:-08:00:00};   MEM_teachers=${MEM_teachers:-60G};   CPUS_teachers=${CPUS_teachers:-12}
TIME_main=${TIME_main:-06:00:00};           MEM_main=${MEM_main:-60G};           CPUS_main=${CPUS_main:-12}
TIME_baselines=${TIME_baselines:-08:00:00}; MEM_baselines=${MEM_baselines:-60G}; CPUS_baselines=${CPUS_baselines:-12}
TIME_ablations=${TIME_ablations:-16:00:00}; MEM_ablations=${MEM_ablations:-60G}; CPUS_ablations=${CPUS_ablations:-12}
TIME_finetune=${TIME_finetune:-10:00:00};   MEM_finetune=${MEM_finetune:-60G};   CPUS_finetune=${CPUS_finetune:-12}
TIME_imagenet=${TIME_imagenet:-2-00:00:00}; MEM_imagenet=${MEM_imagenet:-60G};   CPUS_imagenet=${CPUS_imagenet:-12}
TIME_mlp=${TIME_mlp:-02:00:00};             MEM_mlp=${MEM_mlp:-16G};             CPUS_mlp=${CPUS_mlp:-4}
# Sequential-refit phases. Local A1000: ~45 s refit per pruned ResNet-56 (up to ~100 s VGG-16) at 2048 images; the
# sensitivity profiles come from the finished main_flops / baselines_flops runs (--sens_from). Expected on an
# A100: seqmain 24 rows ~0.5 h, seqbaselines 84 rows ~1.5-2.5 h, a seqablations line 3 rows ~5-20 min (8192
# samples ~4x). The limits leave room for re-profiling (~1.5 h per profile) if a source suite.json is missing;
# a requeued task resumes from its suite.json.
TIME_seqmain=${TIME_seqmain:-08:00:00};           MEM_seqmain=${MEM_seqmain:-60G};           CPUS_seqmain=${CPUS_seqmain:-12}
TIME_seqbaselines=${TIME_seqbaselines:-10:00:00}; MEM_seqbaselines=${MEM_seqbaselines:-60G}; CPUS_seqbaselines=${CPUS_seqbaselines:-12}
TIME_seqablations=${TIME_seqablations:-04:00:00}; MEM_seqablations=${MEM_seqablations:-60G}; CPUS_seqablations=${CPUS_seqablations:-12}
# seqimagenet: the imagenet runs with the sequential refit. Cost is dominated by evaluating each pruned model on
# the 50k val images (estimate ~2-4 min each on an A100 with 11 decode workers reading tar shards from /shared)
# plus the refit (~53 layers x 2048 images, est. 1-3 min per row); sensitivity profiles come from the imagenet
# suite.json (--sens_from), else are recomputed (the bulk of the 2-day imagenet limit). UNMEASURED estimates:
# main ~10-15 rows / baselines ~25 rows x ~5 min = 1-3 h; 1-12:00:00 leaves room for re-profiling.
TIME_seqimagenet=${TIME_seqimagenet:-1-12:00:00}; MEM_seqimagenet=${MEM_seqimagenet:-60G}; CPUS_seqimagenet=${CPUS_seqimagenet:-12}
# seqimagenet_fix: 18 tasks (ResNet-50 seeds 0-2 x fixA/B/C x {no seq, seq}), 9 budget rows each, profiles reused;
# UNMEASURED ~1-2 h per task (re-profiling, if the source suite.json is missing, adds ~1 h)
TIME_seqimagenet_fix=${TIME_seqimagenet_fix:-12:00:00}; MEM_seqimagenet_fix=${MEM_seqimagenet_fix:-60G}; CPUS_seqimagenet_fix=${CPUS_seqimagenet_fix:-12}
# vit / vitseq: DeiT-T/S/B and ViT-B/16 (explore_results/TRANSFORMERS.md); 24 tasks each (4 models x seeds 0-2 x
# {mlp ratio, FLOPs}). A task: causal scores (256 images; measured 0.1-0.65 ms per unit-image for DeiT-T on the
# local A1000, extrapolated to an A100: DeiT-T/S ~2-10 min, ViT-B/DeiT-B ~0.5-1.5 h; cached across the mlp/flops
# lines of a model+seed via $CMI_CACHE_DIR), one
# sensitivity profile (~30-60 min for the Base models), then 48-80 rows of ~1-3 min (eval on the 50k val images;
# vitseq adds the refit, est. 1-2 min per row for the Base models). UNMEASURED on the cluster; the limit leaves
# 3-5x headroom and a requeued task resumes from its suite.json.
TIME_vit=${TIME_vit:-1-00:00:00};       MEM_vit=${MEM_vit:-60G};       CPUS_vit=${CPUS_vit:-12}
TIME_vitseq=${TIME_vitseq:-1-00:00:00}; MEM_vitseq=${MEM_vitseq:-60G}; CPUS_vitseq=${CPUS_vitseq:-12}
# vitfix (explore_results/VIT_BUDGET_SEQ.md): 96 tasks (4 models x seeds 0-2 x {mlp, flops} x {fixA, fixB,
# seq8k_fixA, seq8knohead_fixA}); 3-4 budgeted configs x 3-5 targets, profiles reused (--sens_from); the seq lines
# refit on 8192 images with the streams offloaded to the CPU. UNMEASURED: ~0.3-2 h per task for the Base models.
TIME_vitfix=${TIME_vitfix:-12:00:00}; MEM_vitfix=${MEM_vitfix:-96G}; CPUS_vitfix=${CPUS_vitfix:-12}
# cifarfix: 60 tasks (CIFAR-10 ResNet-56/VGG-16/ResNet-18 + CIFAR-100 ResNet-56/VGG-16 x seeds 0-2 x {main budget
# rows, budgeted baselines selectors} x {no seq, seq}), fixA, profiles reused. Comparable runs (suite timings and
# logs, gpu2): main_flops budget rows <=11 min incl. the ResNet-56 profile, baselines_flops sens rows 4-8 min,
# seq variants 1-8 min; so ~2-15 min per task. 2 h covers re-profiling/re-scoring if a source file is missing.
TIME_cifarfix=${TIME_cifarfix:-02:00:00}; MEM_cifarfix=${MEM_cifarfix:-60G}; CPUS_cifarfix=${CPUS_cifarfix:-12}
# r50fixsel: 8 tasks. ResNet-50 baselines --budgets sens (39 rows; measured sens rows 49 min, seq 76-84 min, plus
# ~2 min startup with cached baseline scores) x seeds 0-2 x {no seq, seq}; ResNet-18 seed 0 main budget rows
# (measured 24 min incl. profile / 8 min seq). A cache miss adds ~70 min of baseline scoring and ~65 min profiling.
TIME_r50fixsel=${TIME_r50fixsel:-06:00:00}; MEM_r50fixsel=${MEM_r50fixsel:-60G}; CPUS_r50fixsel=${CPUS_r50fixsel:-12}

# Phase order and dependencies: a phase listed in DEPENDS_<phase> waits for those phases (afterok).
PHASES="teachers main baselines ablations finetune imagenet mlp"
# Opt-in phases (not in PHASES, so a bare submit_all.sh doesn't resubmit them): seqmain seqbaselines seqablations
# seqimagenet seqimagenet_fix vit vitseq vitfix cifarfix r50fixsel
DEPENDS_main="teachers"
DEPENDS_baselines="teachers"
DEPENDS_ablations="teachers"
DEPENDS_finetune="teachers"
DEPENDS_imagenet=""
DEPENDS_mlp=""
DEPENDS_seqmain=""        # teachers and the paper runs (for --sens_from) already exist on the cluster
DEPENDS_seqbaselines=""
DEPENDS_seqablations=""
# submitted together with imagenet (hpc/imagenet_run.sh --submit) the seq runs wait for it, so --sens_from finds
# the profiles; afterok means a failed imagenet task holds them (scancel or resubmit with --phase seqimagenet)
DEPENDS_seqimagenet="imagenet"
# opt-in: hpc/submit_all.sh --phase vit --phase vitseq (vitseq waits for vit, whose suite.json has the profiles)
DEPENDS_vit=""
DEPENDS_vitseq="vit"
DEPENDS_vitfix=""            # the vit profiles (--sens_from) already exist on the cluster
DEPENDS_seqimagenet_fix=""   # the imagenet profiles (--sens_from) already exist on the cluster
DEPENDS_cifarfix=""          # main_flops / baselines_flops profiles (--sens_from) already exist on the cluster
DEPENDS_r50fixsel=""

# --- profilefix / cifarfloor (explore_results/REVIEW_FIX_PROFILER.md; opt-in, not in PHASES) ---------------------
# profilefix: 60 tasks. CIFAR 5 settings x seeds 0-2 x {no seq, seq} (ours, unified profiler, no floor/min-keep):
# one re-profile (measured paper profiles on gpu2: ResNet-56 ~210 s, VGG-16 ~90 s, ResNet-18 ~60 s) + 3 rows of
# ~2-8 min -> <15 min. ResNet-50 seeds 0-2 x {no seq, seq}: re-profile ~21 min (measured 1206-1269 s) + 3 rows
# (~40 s eval, seq rows a few min) + cached causal scores (~2 min, ~35 min on a cache miss) -> ~0.5-1.2 h.
# DeiT-S/B mlp ratios x seeds 0-2 x {pbn, pbn_min03} x {no seq, seq}: profile 1-3 min, 5 rows of 0.7-3.5 min,
# causal scores cached (miss: DeiT-B ~38 min) -> <1.2 h. 6 h leaves 5x headroom; a requeue resumes.
TIME_profilefix=${TIME_profilefix:-06:00:00}; MEM_profilefix=${MEM_profilefix:-60G}; CPUS_profilefix=${CPUS_profilefix:-12}
DEPENDS_profilefix=""        # teachers and causal-score caches already exist on the cluster
# cifarfloor: 30 tasks (CIFAR 5 settings x seeds 0-2 x {no seq, seq}), floor only, profiles reused from main_flops;
# like cifarfix's main lines (measured 2-11 min). 2 h covers a re-profile if a source file is missing.
TIME_cifarfloor=${TIME_cifarfloor:-02:00:00}; MEM_cifarfloor=${MEM_cifarfloor:-60G}; CPUS_cifarfloor=${CPUS_cifarfloor:-12}
DEPENDS_cifarfloor=""
