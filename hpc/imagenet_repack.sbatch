#!/bin/bash -l
#SBATCH --job-name=cmi_inrepack
#SBATCH --partition=long
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x_%j.out
# Repack original ILSVRC / compressed ImageNet archives into WebDataset shards on scratch (CPU only; nothing is
# extracted; see src/utils/imagenet_repack.py). Submit from the project directory (logs/ must exist):
#
#   sbatch hpc/imagenet_repack.sbatch --train ILSVRC2012_img_train.tar --val ILSVRC2012_img_val.tar \
#       [--val_labels ILSVRC2012_devkit_t12.tar.gz] --train_subset 16384 --seed 0
#
# Paths are relative to the dataset root (module datasets/imagenet-1k / $IMAGENET_SRC_ROOT). Output: $IMAGENET_WDS
# (default /shared/scratch/$USER/imagenet_wds/{train,val}). Resumable: resubmit the same command after a failure
# or time-out; finished shards are skipped. --train_subset 16384 (= 4 x the 4096-image calibration request; minutes)
# is all the suite needs; --train_subset 0 repacks all 1,281,167 train images (~140 GB, hours; set --time 2-00:00:00).
# When train and val are complete and val has 50,000 images / 1000 classes, hpc/imagenet_layout.env is (re)written
# to point the suite at the repacked shards.
set -uo pipefail
PROJECT_DIR=${PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$PROJECT_DIR" || exit 1
# shellcheck source=/dev/null
source hpc/config.sh
for m in $IMAGENET_MODULES; do module load "$m" 2>&1 || echo "=== warning: module load $m failed"; done
SRC=${IMAGENET_SRC_ROOT:-${IMAGENET1K_ROOT:-$AIP_DATASETS/imagenet-1k}}
OUT=${IMAGENET_WDS:-/shared/scratch/$USER/imagenet_wds}
case "$OUT" in /shared/datasets*) echo "refusing to write under /shared/datasets" >&2; exit 2 ;; esac
mkdir -p "$OUT" logs
echo "=== $(date -Is) repack on $(hostname): $SRC -> $OUT; args: $*"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
$PY -m src.utils.imagenet_repack --src_root "$SRC" --out "$OUT" "$@"
rc=$?
echo "=== $(date -Is) repack exit code $rc"
[ "$rc" = 0 ] || exit "$rc"
if [ -f "$OUT/train/_COMPLETE.json" ] && [ -f "$OUT/val/_COMPLETE.json" ]; then
  if $PY - "$OUT/val/_COMPLETE.json" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
ok = c["images"] == 50000 and c["classes"] == 1000 and c["per_class_min"] == 50 == c["per_class_max"]
print("val counts", c, "OK" if ok else "NOT 50000 x 1000 x 50")
sys.exit(0 if ok else 1)
EOF
  then
    cat > hpc/imagenet_layout.env <<EOF
# written by hpc/imagenet_repack.sbatch (job ${SLURM_JOB_ID:-?}, $(date -Is)); sourced by hpc/config.sh.
# Explicitly exported variables still win (':=' only fills unset ones). Delete to reconfigure.
: "\${IMAGENET_ROOT:=$OUT}"
: "\${IMAGENET_FORMAT:=wds}"
: "\${IMAGENET_TRAIN_PATTERN:=train/*.tar}"
: "\${IMAGENET_VAL_PATTERN:=val/*.tar}"
EOF
    echo "=== wrote hpc/imagenet_layout.env (IMAGENET_ROOT=$OUT)"
  else
    echo "=== val counts wrong: hpc/imagenet_layout.env NOT written; check --val / --val_labels" >&2
    exit 1
  fi
fi
exit 0
