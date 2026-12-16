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

# --- per-phase partition / GPU type / throttle / staging (winter campaign, explore_results/CAMPAIGN_WINTER.md) -------
# submit_all.sh reads, per phase, PARTITION_<phase> (default $PARTITION), MAXPAR_<phase> (default $MAX_PARALLEL) and
# STAGE_<phase> (IMAGENET_STAGE for that phase: "" | tmpdir | localscratch; default $IMAGENET_STAGE). The gres type
# comes from GRES_TYPE_<partition> when the phase uses exactly one partition (several partitions: no type).
# gpu2's type is the one every array so far ran with (GPU_TYPE). The gpu1 / h200 type names are only INFERRED from
# the sinfo GPU column above (A100-SXM4-40GB, H200), so they are left empty = "any GPU of that partition", which is
# the same request on a single-type partition and cannot fail on a wrong name. To pin them, check
#   sinfo -p gpu1,h200 -o "%P %G"      # e.g. gpu:A100-SXM4-40GB:4 / gpu:H200:8 (UNCONFIRMED)
# and set GRES_TYPE_gpu1=... / GRES_TYPE_h200=... here or in the environment.
GRES_TYPE_gpu2=${GRES_TYPE_gpu2-$GPU_TYPE}
GRES_TYPE_gpu1=${GRES_TYPE_gpu1-}
GRES_TYPE_h200=${GRES_TYPE_h200-}
# Node shapes (CONFIRMED sinfo): h200 128 CPUs / 3095000 MB / 8 GPUs -> 16 CPUs + 120G per 1-GPU task lets 8 share a node;
# gpu1 96 CPUs / 515000 MB / 4 GPUs (24 CPUs + 120G fit; CIFAR does not need more than gpu2's 12 CPUs + 60G).
# /localscratch exists only on h200 nodes: ImageNet phases there stage the shards they read (calibration shards + the
# 50k val shards, ~7 GB per task, UNMEASURED free space) into a per-task directory that is deleted at the end.
# Timings: [measured] = wall-clock of comparable arrays in logs/ (gpu2 A100-PCIe); H200 / A100-SXM4 should not be slower.

# cifarfloor (30, defined above): gpu2. [measured] cifarfix main lines 2-8 min.
PARTITION_cifarfloor=${PARTITION_cifarfloor:-gpu2}; MAXPAR_cifarfloor=${MAXPAR_cifarfloor:-8}
# rules_pbn: 6 tasks, ResNet-50 baselines --budgets sens with the unified profiler (+- seq). [measured] r50fixsel's
# identical lines 0.44 h / 1.30 h (seq) with cached scores; a cache miss adds ~70 min scoring + ~20 min profile.
TIME_rules_pbn=${TIME_rules_pbn:-08:00:00}; MEM_rules_pbn=${MEM_rules_pbn:-120G}; CPUS_rules_pbn=${CPUS_rules_pbn:-16}
PARTITION_rules_pbn=${PARTITION_rules_pbn:-h200}; MAXPAR_rules_pbn=${MAXPAR_rules_pbn:-6}; STAGE_rules_pbn=${STAGE_rules_pbn-localscratch}
DEPENDS_rules_pbn=""          # profilefix's main_flops_pbn (--sens_from) and the score caches exist on the cluster
# rules_pbn_cifar: 30 tasks, the CIFAR counterpart of rules_pbn with the CIFAR default reference (rtrain2048): baselines
# --budgets sens --repairs lsq, 13 rules (14 with the refit: + DeepAbstract), 5 settings x seeds 0-2 x +- seq, targets
# 30 50 70. Profile reused from pbn_recal_variants' main_flops_pbn_rtrain2048 (day 1), score caches exist. [measured]
# cifarfix's baselines --budgets sens lines (same work, fixA instead of pbn; gpu2): 0.047-0.060 h without the refit
# (that with lsq + none repairs, here lsq only), 0.063-0.138 h with it -> ~2.1 GPU-h total. A missing profile adds
# ~0.07 h (rtrain2048 ResNet-56 profile).
TIME_rules_pbn_cifar=${TIME_rules_pbn_cifar:-02:00:00}; MEM_rules_pbn_cifar=${MEM_rules_pbn_cifar:-60G}; CPUS_rules_pbn_cifar=${CPUS_rules_pbn_cifar:-12}
PARTITION_rules_pbn_cifar=${PARTITION_rules_pbn_cifar:-gpu1}; MAXPAR_rules_pbn_cifar=${MAXPAR_rules_pbn_cifar:-8}
DEPENDS_rules_pbn_cifar=""    # main_flops_pbn_rtrain2048 of seeds 0-2 exists (pbn_recal_variants, day 1)
# pbn_recal_variants (60) / _seq (60) (review E1): CIFAR ours, targets 30 50 70, re-estimation set in {augmented 320,
# clean 2048, augmented 2048, clean 5120}. [measured] profilefix CIFAR pbn tasks 1-3 min incl. one profile (ResNet-56
# ~210 s); a profile point costs ~(recal + 16 KL) batches, so 2048 images ~3.5x and 5120 ~7x [estimated]; a
# 5120-image ResNet-56 profile is ~6 min. The _seq phase waits and reuses the profiles.
TIME_pbn_recal_variants=${TIME_pbn_recal_variants:-02:00:00}; MEM_pbn_recal_variants=${MEM_pbn_recal_variants:-60G}; CPUS_pbn_recal_variants=${CPUS_pbn_recal_variants:-12}
PARTITION_pbn_recal_variants=${PARTITION_pbn_recal_variants:-gpu1}; MAXPAR_pbn_recal_variants=${MAXPAR_pbn_recal_variants:-8}
DEPENDS_pbn_recal_variants=""
TIME_pbn_recal_variants_seq=${TIME_pbn_recal_variants_seq:-02:00:00}; MEM_pbn_recal_variants_seq=${MEM_pbn_recal_variants_seq:-60G}; CPUS_pbn_recal_variants_seq=${CPUS_pbn_recal_variants_seq:-12}
PARTITION_pbn_recal_variants_seq=${PARTITION_pbn_recal_variants_seq:-gpu1}; MAXPAR_pbn_recal_variants_seq=${MAXPAR_pbn_recal_variants_seq:-8}
DEPENDS_pbn_recal_variants_seq="pbn_recal_variants"
# orderdep: 30 tasks, ResNet-56 / VGG-16 CIFAR-10, legacy profiler in different config orders vs --fixed_data, no
# --sens_from. [measured] main ResNet-56 0.21 h (all configs); ablations 1.3 h (ResNet-56, 9 factors) / 0.55 h (VGG-16);
# causal_weight + reserve_share = 9 profiles -> ~0.6 h ResNet-56 [estimated].
TIME_orderdep=${TIME_orderdep:-04:00:00}; MEM_orderdep=${MEM_orderdep:-60G}; CPUS_orderdep=${CPUS_orderdep:-12}
PARTITION_orderdep=${PARTITION_orderdep:-gpu2}; MAXPAR_orderdep=${MAXPAR_orderdep:-8}
DEPENDS_orderdep=""
# seeds_extra_*: seeds 3 and 4 of the headline rows. ResNet-50 [measured]: imagenet main 1.4 h, pbn 0.2 h (incl.
# profile), seq pbn 0.2 h, seqimagenet main 0.8 h, fixA 0.12 h / seq 0.3 h (+ ~1 h if a profile must be recomputed).
TIME_seeds_extra_r50=${TIME_seeds_extra_r50:-12:00:00}; MEM_seeds_extra_r50=${MEM_seeds_extra_r50:-120G}; CPUS_seeds_extra_r50=${CPUS_seeds_extra_r50:-16}
PARTITION_seeds_extra_r50=${PARTITION_seeds_extra_r50:-h200}; MAXPAR_seeds_extra_r50=${MAXPAR_seeds_extra_r50:-6}; STAGE_seeds_extra_r50=${STAGE_seeds_extra_r50-localscratch}
DEPENDS_seeds_extra_r50=""
TIME_seeds_extra_r50_dep=${TIME_seeds_extra_r50_dep:-08:00:00}; MEM_seeds_extra_r50_dep=${MEM_seeds_extra_r50_dep:-120G}; CPUS_seeds_extra_r50_dep=${CPUS_seeds_extra_r50_dep:-16}
PARTITION_seeds_extra_r50_dep=${PARTITION_seeds_extra_r50_dep:-h200}; MAXPAR_seeds_extra_r50_dep=${MAXPAR_seeds_extra_r50_dep:-6}; STAGE_seeds_extra_r50_dep=${STAGE_seeds_extra_r50_dep-localscratch}
DEPENDS_seeds_extra_r50_dep="seeds_extra_r50"
# CIFAR [measured]: teachers 0.2-0.64 h; main 0.07-0.21 h; pbn rtrain2048 incl. its profile 0.5-4 min (pbn_recal_variants:
# 0.014-0.070 h); seqmain / fixA / fixB lines 1-8 min. The pbn lines use the rtrain2048 reference (CIFAR default).
TIME_seeds_extra_teachers=${TIME_seeds_extra_teachers:-04:00:00}; MEM_seeds_extra_teachers=${MEM_seeds_extra_teachers:-60G}; CPUS_seeds_extra_teachers=${CPUS_seeds_extra_teachers:-12}
PARTITION_seeds_extra_teachers=${PARTITION_seeds_extra_teachers:-gpu1}; MAXPAR_seeds_extra_teachers=${MAXPAR_seeds_extra_teachers:-10}
DEPENDS_seeds_extra_teachers=""
TIME_seeds_extra_cifar=${TIME_seeds_extra_cifar:-03:00:00}; MEM_seeds_extra_cifar=${MEM_seeds_extra_cifar:-60G}; CPUS_seeds_extra_cifar=${CPUS_seeds_extra_cifar:-12}
PARTITION_seeds_extra_cifar=${PARTITION_seeds_extra_cifar:-gpu1}; MAXPAR_seeds_extra_cifar=${MAXPAR_seeds_extra_cifar:-8}
DEPENDS_seeds_extra_cifar="seeds_extra_teachers"
TIME_seeds_extra_cifar_dep=${TIME_seeds_extra_cifar_dep:-02:00:00}; MEM_seeds_extra_cifar_dep=${MEM_seeds_extra_cifar_dep:-60G}; CPUS_seeds_extra_cifar_dep=${CPUS_seeds_extra_cifar_dep:-12}
PARTITION_seeds_extra_cifar_dep=${PARTITION_seeds_extra_cifar_dep:-gpu1}; MAXPAR_seeds_extra_cifar_dep=${MAXPAR_seeds_extra_cifar_dep:-8}
DEPENDS_seeds_extra_cifar_dep="seeds_extra_cifar"

# --- winter campaign: review additions (explore_results/CAMPAIGN_WINTER.md) ----------------------------------------
# REQUIRE_CLEAN_<phase>=1: run_array.sbatch refuses to start a task when tracked files outside results/ differ from
# HEAD (git status --porcelain), and submit_all.sh refuses to submit (E4a: reruns from a clean tagged commit).
# profilefix_clean_* (E4a): the 60 profilefix lines into *_clean out_dirs, profiles recomputed. [measured] profilefix
# CIFAR 0.01-0.05 h/task, ResNet-50 0.19-0.21 h, DeiT-S 0.10-0.12 h, DeiT-B 0.24-0.30 h.
TIME_profilefix_clean_cifar=${TIME_profilefix_clean_cifar:-02:00:00}; MEM_profilefix_clean_cifar=${MEM_profilefix_clean_cifar:-60G}; CPUS_profilefix_clean_cifar=${CPUS_profilefix_clean_cifar:-12}
PARTITION_profilefix_clean_cifar=${PARTITION_profilefix_clean_cifar:-gpu1}; MAXPAR_profilefix_clean_cifar=${MAXPAR_profilefix_clean_cifar:-8}
DEPENDS_profilefix_clean_cifar=""; REQUIRE_CLEAN_profilefix_clean_cifar=1
TIME_profilefix_clean_imagenet=${TIME_profilefix_clean_imagenet:-04:00:00}; MEM_profilefix_clean_imagenet=${MEM_profilefix_clean_imagenet:-120G}; CPUS_profilefix_clean_imagenet=${CPUS_profilefix_clean_imagenet:-16}
PARTITION_profilefix_clean_imagenet=${PARTITION_profilefix_clean_imagenet:-h200}; MAXPAR_profilefix_clean_imagenet=${MAXPAR_profilefix_clean_imagenet:-8}; STAGE_profilefix_clean_imagenet=${STAGE_profilefix_clean_imagenet-localscratch}
DEPENDS_profilefix_clean_imagenet=""; REQUIRE_CLEAN_profilefix_clean_imagenet=1
# stream_ablation (E14): 18 CIFAR seq lines (stream vs local refit target). [measured] profilefix seq 0.01-0.05 h.
TIME_stream_ablation=${TIME_stream_ablation:-02:00:00}; MEM_stream_ablation=${MEM_stream_ablation:-60G}; CPUS_stream_ablation=${CPUS_stream_ablation:-12}
PARTITION_stream_ablation=${PARTITION_stream_ablation:-gpu1}; MAXPAR_stream_ablation=${MAXPAR_stream_ablation:-8}
DEPENDS_stream_ablation=""
# minkeep_sweep_* (E6): min keep 0-0.4 on the pbn budget + --joint_kl_images 512 (CIFAR: rtrain2048 reference, profile
# reused from main_flops_pbn_rtrain2048). [measured] profilefix pbn: CIFAR
# 0.01-0.05 h, ResNet-50 0.19 h; DeiT-T/S ~0.1 h, DeiT-B / ViT-B ~0.24 h (incl. a profile).
TIME_minkeep_sweep_cifar=${TIME_minkeep_sweep_cifar:-02:00:00}; MEM_minkeep_sweep_cifar=${MEM_minkeep_sweep_cifar:-60G}; CPUS_minkeep_sweep_cifar=${CPUS_minkeep_sweep_cifar:-12}
PARTITION_minkeep_sweep_cifar=${PARTITION_minkeep_sweep_cifar:-gpu1}; MAXPAR_minkeep_sweep_cifar=${MAXPAR_minkeep_sweep_cifar:-8}
DEPENDS_minkeep_sweep_cifar=""
TIME_minkeep_sweep_imagenet=${TIME_minkeep_sweep_imagenet:-04:00:00}; MEM_minkeep_sweep_imagenet=${MEM_minkeep_sweep_imagenet:-120G}; CPUS_minkeep_sweep_imagenet=${CPUS_minkeep_sweep_imagenet:-16}
PARTITION_minkeep_sweep_imagenet=${PARTITION_minkeep_sweep_imagenet:-h200}; MAXPAR_minkeep_sweep_imagenet=${MAXPAR_minkeep_sweep_imagenet:-12}; STAGE_minkeep_sweep_imagenet=${STAGE_minkeep_sweep_imagenet-localscratch}
DEPENDS_minkeep_sweep_imagenet=""
# r18_imagenet (E7): tv_resnet18 ours pbn +- seq, then the selection-rule suite. [measured] R18 main 0.58 h (all
# configs), seq main 0.35 h; R50 baselines 2.06 h / seq 2.65 h (R18 ~0.4x [estimated]); seeds 1-2 score caches missing.
TIME_r18_imagenet=${TIME_r18_imagenet:-04:00:00}; MEM_r18_imagenet=${MEM_r18_imagenet:-120G}; CPUS_r18_imagenet=${CPUS_r18_imagenet:-16}
PARTITION_r18_imagenet=${PARTITION_r18_imagenet:-h200}; MAXPAR_r18_imagenet=${MAXPAR_r18_imagenet:-6}; STAGE_r18_imagenet=${STAGE_r18_imagenet-localscratch}
DEPENDS_r18_imagenet=""
TIME_r18_imagenet_rules=${TIME_r18_imagenet_rules:-08:00:00}; MEM_r18_imagenet_rules=${MEM_r18_imagenet_rules:-120G}; CPUS_r18_imagenet_rules=${CPUS_r18_imagenet_rules:-16}
PARTITION_r18_imagenet_rules=${PARTITION_r18_imagenet_rules:-h200}; MAXPAR_r18_imagenet_rules=${MAXPAR_r18_imagenet_rules:-6}; STAGE_r18_imagenet_rules=${STAGE_r18_imagenet_rules-localscratch}
DEPENDS_r18_imagenet_rules="r18_imagenet"
# latency (E8): --dump_kept reruns of seed-0 pbn rows (h200), then experiments/latency_bench.py on an H200 and an
# A100-SXM4 (random weights, no data; torch.compile dominates: a few min per model [estimated]).
TIME_latency_kept=${TIME_latency_kept:-02:00:00}; MEM_latency_kept=${MEM_latency_kept:-120G}; CPUS_latency_kept=${CPUS_latency_kept:-16}
PARTITION_latency_kept=${PARTITION_latency_kept:-h200}; MAXPAR_latency_kept=${MAXPAR_latency_kept:-6}; STAGE_latency_kept=${STAGE_latency_kept-localscratch}
DEPENDS_latency_kept=""
TIME_latency_h200=${TIME_latency_h200:-01:00:00}; MEM_latency_h200=${MEM_latency_h200:-60G}; CPUS_latency_h200=${CPUS_latency_h200:-8}
PARTITION_latency_h200=${PARTITION_latency_h200:-h200}; MAXPAR_latency_h200=${MAXPAR_latency_h200:-1}
DEPENDS_latency_h200="latency_kept"
TIME_latency_a100=${TIME_latency_a100:-01:00:00}; MEM_latency_a100=${MEM_latency_a100:-60G}; CPUS_latency_a100=${CPUS_latency_a100:-8}
PARTITION_latency_a100=${PARTITION_latency_a100:-gpu1}; MAXPAR_latency_a100=${MAXPAR_latency_a100:-1}
DEPENDS_latency_a100="latency_kept"
# latency_v2 (explore_results/LATENCY_V2.md): fair re-timing of the latency_kept kept.json files, same partitions and
# limits as latency_h200 / latency_a100; writes results/latency/v2_<gpu>_*.json (v1 outputs untouched)
TIME_latency_v2_h200=${TIME_latency_v2_h200:-01:00:00}; MEM_latency_v2_h200=${MEM_latency_v2_h200:-60G}; CPUS_latency_v2_h200=${CPUS_latency_v2_h200:-8}
PARTITION_latency_v2_h200=${PARTITION_latency_v2_h200:-h200}; MAXPAR_latency_v2_h200=${MAXPAR_latency_v2_h200:-1}
DEPENDS_latency_v2_h200="latency_kept"
TIME_latency_v2_a100=${TIME_latency_v2_a100:-01:00:00}; MEM_latency_v2_a100=${MEM_latency_v2_a100:-60G}; CPUS_latency_v2_a100=${CPUS_latency_v2_a100:-8}
PARTITION_latency_v2_a100=${PARTITION_latency_v2_a100:-gpu1}; MAXPAR_latency_v2_a100=${MAXPAR_latency_v2_a100:-1}
DEPENDS_latency_v2_a100="latency_kept"
# calibsize_* (calibration-size sweep, explore_results/CALIBSIZE_PLAN.md): --calib_total N in {256..8192}, nested
# per-seed subsets. [measured, logs/] per task incl. a fresh profile: DeiT-B / ViT-B pbn 0.24 h, DeiT-S 0.10 h, DeiT-T
# 0.06 h; ResNet-50 pbn 0.19 h (seq 0.21 h); R56 rtrain2048 0.07 h. New per-N cache keys: every calibsize_vit line
# recomputes its causal scores (timing_table p256: DeiT-B 0.63 h, DeiT-S 0.12 h) -> DeiT-B / ViT-B lines ~0.9 h, 4 h limit.
TIME_calibsize_vit=${TIME_calibsize_vit:-04:00:00}; MEM_calibsize_vit=${MEM_calibsize_vit:-120G}; CPUS_calibsize_vit=${CPUS_calibsize_vit:-16}
PARTITION_calibsize_vit=${PARTITION_calibsize_vit:-h200}; MAXPAR_calibsize_vit=${MAXPAR_calibsize_vit:-12}; STAGE_calibsize_vit=${STAGE_calibsize_vit-localscratch}
DEPENDS_calibsize_vit=""
TIME_calibsize_vit_seq=${TIME_calibsize_vit_seq:-02:00:00}; MEM_calibsize_vit_seq=${MEM_calibsize_vit_seq:-120G}; CPUS_calibsize_vit_seq=${CPUS_calibsize_vit_seq:-16}
PARTITION_calibsize_vit_seq=${PARTITION_calibsize_vit_seq:-h200}; MAXPAR_calibsize_vit_seq=${MAXPAR_calibsize_vit_seq:-12}; STAGE_calibsize_vit_seq=${STAGE_calibsize_vit_seq-localscratch}
DEPENDS_calibsize_vit_seq="calibsize_vit"
TIME_calibsize_r50=${TIME_calibsize_r50:-02:00:00}; MEM_calibsize_r50=${MEM_calibsize_r50:-120G}; CPUS_calibsize_r50=${CPUS_calibsize_r50:-16}
PARTITION_calibsize_r50=${PARTITION_calibsize_r50:-h200}; MAXPAR_calibsize_r50=${MAXPAR_calibsize_r50:-8}; STAGE_calibsize_r50=${STAGE_calibsize_r50-localscratch}
DEPENDS_calibsize_r50=""
TIME_calibsize_r50_dep=${TIME_calibsize_r50_dep:-02:00:00}; MEM_calibsize_r50_dep=${MEM_calibsize_r50_dep:-120G}; CPUS_calibsize_r50_dep=${CPUS_calibsize_r50_dep:-16}
PARTITION_calibsize_r50_dep=${PARTITION_calibsize_r50_dep:-h200}; MAXPAR_calibsize_r50_dep=${MAXPAR_calibsize_r50_dep:-8}; STAGE_calibsize_r50_dep=${STAGE_calibsize_r50_dep-localscratch}
DEPENDS_calibsize_r50_dep="calibsize_r50"
TIME_calibsize_cifar=${TIME_calibsize_cifar:-01:00:00}; MEM_calibsize_cifar=${MEM_calibsize_cifar:-60G}; CPUS_calibsize_cifar=${CPUS_calibsize_cifar:-12}
PARTITION_calibsize_cifar=${PARTITION_calibsize_cifar:-gpu1}; MAXPAR_calibsize_cifar=${MAXPAR_calibsize_cifar:-8}
DEPENDS_calibsize_cifar=""
TIME_calibsize_cifar_dep=${TIME_calibsize_cifar_dep:-01:00:00}; MEM_calibsize_cifar_dep=${MEM_calibsize_cifar_dep:-60G}; CPUS_calibsize_cifar_dep=${CPUS_calibsize_cifar_dep:-12}
PARTITION_calibsize_cifar_dep=${PARTITION_calibsize_cifar_dep:-gpu1}; MAXPAR_calibsize_cifar_dep=${MAXPAR_calibsize_cifar_dep:-8}
DEPENDS_calibsize_cifar_dep="calibsize_cifar"
