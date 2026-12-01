#!/bin/bash
# AI.Panther settings for hpc/submit_all.sh, hpc/run_array.sbatch and hpc/prefetch_weights.sh.
# Edit the variables here only. Anything marked UNCONFIRMED should be checked on the login node first
# (commands in hpc/README.md, section 0).

# --- where things are -------------------------------------------------------------------------------
PROJECT_DIR=${PROJECT_DIR:-/home1/adoyle2025/suave101/CausualMechanisticInterpretability}
export AIP_DATASETS=${AIP_DATASETS:-/shared/datasets}
# Scratch (Lustre, no backup, files purged 60 days after last modification). Home is 100 GB.
SCRATCH=${SCRATCH:-/shared/scratch/$USER/cmi}
export TORCH_HOME=${TORCH_HOME:-$SCRATCH/torch_home}        # torchvision weights (fill with prefetch_weights.sh)
export CMI_CACHE_DIR=${CMI_CACHE_DIR:-$SCRATCH/cache}       # causal scores, baseline scores, ImageNet shard indexes
export UV_CACHE_DIR=${UV_CACHE_DIR:-$SCRATCH/uv_cache}
export UV_OFFLINE=1                                         # compute nodes never resolve or download packages

# Datasets. `module load datasets/cifar-10` sets $CIFAR10_ROOT (older docs: $CIFAR10_DATA); the loaders also
# accept $CIFAR100_ROOT / $CIFAR100_DATA and fall back to $AIP_DATASETS/cifar-10(0), then ./data.
DATASET_MODULES=${DATASET_MODULES:-"datasets/cifar-10 datasets/cifar-100"}
# ImageNet-1k: gated (group ad-idm-ai-panther-datasets-imagenet; ticket required), stored as archives/tar
# shards that must NOT be extracted onto /shared. Layout UNCONFIRMED until access: read
# /shared/datasets/imagenet-1k/README, then set the format and shard globs (relative to IMAGENET_ROOT).
export IMAGENET_ROOT=${IMAGENET_ROOT:-$AIP_DATASETS/imagenet-1k}
export IMAGENET_FORMAT=${IMAGENET_FORMAT:-auto}             # auto | folder (train/ val/ class dirs) | wds (tar shards)
export IMAGENET_TRAIN_PATTERN=${IMAGENET_TRAIN_PATTERN:-}   # e.g. "train/*.tar"; empty = try common names
export IMAGENET_VAL_PATTERN=${IMAGENET_VAL_PATTERN:-}       # e.g. "val/*.tar"
IMAGENET_MODULES=${IMAGENET_MODULES:-"datasets/imagenet-1k"}
# Optional copy of the shards a job reads to node-local storage. /localscratch exists only on h200/h200_mig
# nodes; on gpu1/gpu2 use $TMPDIR (if the site sets it to local disk) or leave empty to read from /shared.
IMAGENET_STAGE=${IMAGENET_STAGE:-}                          # "" | tmpdir | localscratch

# --- Slurm account ----------------------------------------------------------------------------------
PARTITION=${PARTITION:-gpu2}                 # gpu1: gpu01-04 A100-SXM4-40GB; gpu2: gpu05-08 A100-PCIe-40GB; h200; h200_mig
GPU_TYPE=${GPU_TYPE-A100-PCI-40GB}          # gres type: A100-SXM4-40GB | A100-PCI-40GB | H200 | H200-2g.35gb; "" = any
GPUS_PER_TASK=${GPUS_PER_TASK:-1}
ACCOUNT=${ACCOUNT:-}                         # UNCONFIRMED whether needed; empty = cluster default
QOS=${QOS:-}                                 # UNCONFIRMED; empty = cluster default
MAIL=${MAIL-adoyle2025@my.fit.edu}          # END/FAIL notifications (UNCONFIRMED whether mail is delivered); "" = none
NODELIST=${NODELIST:-}                       # e.g. gpu07; empty = any node in the partition
MAX_PARALLEL=${MAX_PARALLEL:-4}              # array tasks running at once per phase (UNCONFIRMED per-user limits)
# Requeue on time limit: UNCONFIRMED whether the site allows --requeue / honours --signal. Set to 0 to submit
# without them; the jobs still resume from their saved state when you resubmit by hand.
USE_REQUEUE=${USE_REQUEUE:-1}

# --- software ---------------------------------------------------------------------------------------
MODULES=${MODULES:-}        # extra modules; none needed (the cu124 torch wheel ships its CUDA runtime)
# The prebuilt venv (run `uv sync` on the login node first). Called directly, so no uv on compute nodes.
PY=${PY:-"$PROJECT_DIR/.venv/bin/python"}

# --- per-phase resources (TIME as D-HH:MM:SS or HH:MM:SS; always set: the GPU partitions default to 1 day)
# gpu2 nodes have 24 cores / ~256 GB for 4 GPUs (UNCONFIRMED): 6 CPUs + 60G per 1-GPU task lets 4 share a node.
TIME_teachers=${TIME_teachers:-08:00:00};   MEM_teachers=${MEM_teachers:-60G};   CPUS_teachers=${CPUS_teachers:-6}
TIME_main=${TIME_main:-06:00:00};           MEM_main=${MEM_main:-60G};           CPUS_main=${CPUS_main:-6}
TIME_baselines=${TIME_baselines:-08:00:00}; MEM_baselines=${MEM_baselines:-60G}; CPUS_baselines=${CPUS_baselines:-6}
TIME_ablations=${TIME_ablations:-16:00:00}; MEM_ablations=${MEM_ablations:-60G}; CPUS_ablations=${CPUS_ablations:-6}
TIME_finetune=${TIME_finetune:-10:00:00};   MEM_finetune=${MEM_finetune:-60G};   CPUS_finetune=${CPUS_finetune:-6}
TIME_imagenet=${TIME_imagenet:-2-00:00:00}; MEM_imagenet=${MEM_imagenet:-60G};   CPUS_imagenet=${CPUS_imagenet:-6}
TIME_mlp=${TIME_mlp:-02:00:00};             MEM_mlp=${MEM_mlp:-16G};             CPUS_mlp=${CPUS_mlp:-4}

# Phase order and dependencies: a phase listed in DEPENDS_<phase> waits for those phases (afterok).
PHASES="teachers main baselines ablations finetune imagenet mlp"
DEPENDS_main="teachers"
DEPENDS_baselines="teachers"
DEPENDS_ablations="teachers"
DEPENDS_finetune="teachers"
DEPENDS_imagenet=""
DEPENDS_mlp=""
