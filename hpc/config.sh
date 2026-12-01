#!/bin/bash
# AI.Panther settings for hpc/submit_all.sh and hpc/run_array.sbatch. Edit the variables here only.

# --- where things are -------------------------------------------------------------------------------
PROJECT_DIR=${PROJECT_DIR:-/home1/adoyle2025/suave101/CausualMechanisticInterpretability}
export AIP_DATASETS=${AIP_DATASETS:-/shared/datasets}
# torchvision expects <root>/cifar-10-batches-py and <root>/cifar-100-python inside these roots
export CIFAR10_ROOT=${CIFAR10_ROOT:-$AIP_DATASETS/cifar-10}
export CIFAR100_ROOT=${CIFAR100_ROOT:-$AIP_DATASETS/cifar-100}
# ImageFolder root with train/ and val/ (1000 class folders each). Confirm the real path on the login node.
export IMAGENET_ROOT=${IMAGENET_ROOT:-$AIP_DATASETS/imagenet}

# --- Slurm account ----------------------------------------------------------------------------------
PARTITION=${PARTITION:-gpu2}
ACCOUNT=${ACCOUNT:-}        # e.g. --account; empty = cluster default
QOS=${QOS:-}                # empty = cluster default
MAIL=${MAIL:-}              # e-mail for END/FAIL notifications; empty = none
GPUS_PER_TASK=${GPUS_PER_TASK:-1}
NODELIST=${NODELIST:-}      # e.g. gpu07 to pin the 4x A100 node; empty = any node in the partition
MAX_PARALLEL=${MAX_PARALLEL:-4}   # array tasks running at once per phase (gpu07 has 4 GPUs)

# --- software ---------------------------------------------------------------------------------------
MODULES=${MODULES:-}        # e.g. "cuda/12.4"; empty = load nothing (uv's torch wheel ships its own CUDA runtime)
PY=${PY:-"uv run python"}   # what runs each plan line

# --- per-phase resources (TIME as HH:MM:SS) ---------------------------------------------------------
TIME_teachers=${TIME_teachers:-06:00:00};   MEM_teachers=${MEM_teachers:-32G};   CPUS_teachers=${CPUS_teachers:-8}
TIME_main=${TIME_main:-04:00:00};           MEM_main=${MEM_main:-32G};           CPUS_main=${CPUS_main:-8}
TIME_baselines=${TIME_baselines:-06:00:00}; MEM_baselines=${MEM_baselines:-32G}; CPUS_baselines=${CPUS_baselines:-8}
TIME_ablations=${TIME_ablations:-12:00:00}; MEM_ablations=${MEM_ablations:-32G}; CPUS_ablations=${CPUS_ablations:-8}
TIME_finetune=${TIME_finetune:-08:00:00};   MEM_finetune=${MEM_finetune:-32G};   CPUS_finetune=${CPUS_finetune:-8}
TIME_imagenet=${TIME_imagenet:-24:00:00};   MEM_imagenet=${MEM_imagenet:-96G};   CPUS_imagenet=${CPUS_imagenet:-16}
TIME_mlp=${TIME_mlp:-02:00:00};             MEM_mlp=${MEM_mlp:-16G};             CPUS_mlp=${CPUS_mlp:-4}

# Phase order and dependencies: a phase listed in DEPENDS_<phase> waits for those phases (afterok).
PHASES="teachers main baselines ablations finetune imagenet mlp"
DEPENDS_main="teachers"
DEPENDS_baselines="teachers"
DEPENDS_ablations="teachers"
DEPENDS_finetune="teachers"
DEPENDS_imagenet=""
DEPENDS_mlp=""
