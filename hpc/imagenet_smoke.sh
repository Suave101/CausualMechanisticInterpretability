#!/bin/bash -l
# ImageNet smoke test on one gpu2 GPU (run from the LOGIN node; it calls srun and waits, < 1 h):
#   1. experiments/imagenet_check.py: 50,000 val images, labels 0..999 with 50 per class, a class-diverse
#      calibration subset, pretrained top-1 ResNet-18 ~69.76% / ResNet-50 ~76.13% (+-0.5) on the full val
#      -> results/imagenet_check.json ("pass": true is required by hpc/imagenet_run.sh --submit)
#   2. the suite on real data: tv_resnet18 --smoke --imagenet_calib 64 (pipeline only; output on scratch)
#
#   hpc/imagenet_smoke.sh            # run it
#   hpc/imagenet_smoke.sh --print    # only print the srun command
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=hpc/config.sh
source "$HERE/config.sh"
SMOKE_OUT=${SMOKE_OUT:-$SCRATCH/smoke_imagenet_real}
INNER="cd '$PROJECT_DIR' && source hpc/config.sh && _r=\$IMAGENET_ROOT && \
for m in $IMAGENET_MODULES; do module load \$m; done; export IMAGENET_ROOT=\$_r; \
export PYTHONUNBUFFERED=1; mkdir -p \"\$TORCH_HOME\" \"\$CMI_CACHE_DIR\"; \
echo IMAGENET_ROOT=\$IMAGENET_ROOT FORMAT=\$IMAGENET_FORMAT TRAIN=\$IMAGENET_TRAIN_PATTERN VAL=\$IMAGENET_VAL_PATTERN; \
nvidia-smi -L; \
\$PY experiments/imagenet_check.py --models tv_resnet18 tv_resnet50 --num_workers 11 --out results/imagenet_check.json; \
rc1=\$?; \
\$PY experiments/experiment_restructuring_suite.py --model tv_resnet18 --dataset imagenet --seed 0 --smoke \
--suite main --budget_metric flops --targets 50 --imagenet_calib 64 --num_workers 11 --no_report \
--out_dir '$SMOKE_OUT'; rc2=\$?; \
echo \"=== imagenet_check exit \$rc1, suite smoke exit \$rc2\"; exit \$((rc1 + rc2))"
CMD=(srun -p gpu2 --gres=gpu:1 --cpus-per-task=12 --mem=60G -t 01:00:00 --job-name=cmi_insmoke bash -lc "$INNER")
if [ "${1:-}" = "--print" ]; then
  printf '%q ' "${CMD[@]}"; echo
  exit 0
fi
cd "$PROJECT_DIR" 2>/dev/null || cd "$HERE/.." || exit 1
echo "=== $(date -Is) ${CMD[*]:0:9} bash -lc <check + suite smoke>"
"${CMD[@]}"
rc=$?
echo "=== smoke exit code $rc (results/imagenet_check.json; suite output $SMOKE_OUT)"
exit $rc
