#!/bin/bash -l
#SBATCH --job-name=cmi
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
# Partition, time, memory, CPUs, GPUs, the array range and (if USE_REQUEUE=1) --requeue
# --signal=B:USR1@300 are set by hpc/submit_all.sh on the sbatch command line. Runs line $SLURM_ARRAY_TASK_ID of $PLAN as `$PY <line>` from $PROJECT_DIR.
#
# Requeue: 300 s before the time limit Slurm sends USR1 to this batch shell. The trap forwards it to the
# Python process (the teacher trainer stops at the next batch and keeps its per-epoch resume state; a
# suite simply stops, it resumes from suite.json) and requeues this array task.

set -u
: "${PLAN:?PLAN (plan file) must be exported by submit_all.sh}"
: "${PROJECT_DIR:?PROJECT_DIR must be exported by submit_all.sh}"
cd "$PROJECT_DIR" || exit 1
# shellcheck source=/dev/null
source hpc/config.sh

LINE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$PLAN")
if [ -z "$LINE" ]; then
  echo "no line ${SLURM_ARRAY_TASK_ID} in $PLAN"
  exit 0
fi
# DataLoader workers follow the allocation: one CPU for the main process, the rest for workers.
if [ -n "${SLURM_CPUS_PER_TASK:-}" ] && [ "$SLURM_CPUS_PER_TASK" -gt 1 ]; then
  LINE=$(printf '%s\n' "$LINE" | sed -E "s/--num_workers [0-9]+/--num_workers $((SLURM_CPUS_PER_TASK - 1))/")
fi

# dataset modules only set path variables ($CIFAR10_ROOT, ...); a missing module is not fatal
MODS="$DATASET_MODULES $MODULES"
case "$LINE" in *"--dataset imagenet"*) MODS="$MODS $IMAGENET_MODULES" ;; esac
_IMAGENET_ROOT=$IMAGENET_ROOT   # keep the configured root even if the module exports its own IMAGENET_ROOT
for m in $MODS; do
  module load "$m" 2>&1 || echo "=== warning: module load $m failed"
done
export IMAGENET_ROOT=$_IMAGENET_ROOT
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TORCH_HOME" "$CMI_CACHE_DIR" 2>/dev/null || true
case "$IMAGENET_STAGE" in
  tmpdir) export IMAGENET_STAGE_DIR="${TMPDIR:-/tmp}/cmi_imagenet_${SLURM_JOB_ID:-$$}" ;;
  # one directory per task: concurrent tasks on a node never write the same staged file, and it is removed at the end
  localscratch) export IMAGENET_STAGE_DIR="/localscratch/$USER/cmi_imagenet_${SLURM_JOB_ID:-$$}" ;;
esac

echo "=== $(date -Is) job ${SLURM_ARRAY_JOB_ID:-?}_${SLURM_ARRAY_TASK_ID} (${SLURM_JOB_ID:-?}) on $(hostname) restart=${SLURM_RESTART_COUNT:-0}"
echo "=== git $(git rev-parse HEAD 2>/dev/null) $(git status --porcelain 2>/dev/null | wc -l | tr -d ' ') dirty files"
if [ "${REQUIRE_CLEAN:-0}" = 1 ]; then
  # E4a: reruns must come from a clean (tagged) commit; results/ and logs/ may change, tracked code may not
  DIRTY=$(git status --porcelain --untracked-files=no -- . ':(exclude)results' ':(exclude)logs' 2>&1)
  if [ -n "$DIRTY" ]; then
    echo "=== ERROR: REQUIRE_CLEAN=1 but tracked files differ from HEAD $(git rev-parse --short HEAD):"
    echo "$DIRTY"
    echo "=== refusing to run (commit / stash, tag, resubmit)"
    exit 3
  fi
  echo "=== clean tree at $(git describe --tags --always --dirty 2>/dev/null)"
fi
echo "=== plan $PLAN line ${SLURM_ARRAY_TASK_ID}"
echo "=== command: $PY $LINE"
echo "=== CIFAR10_ROOT=${CIFAR10_ROOT:-unset} CIFAR100_ROOT=${CIFAR100_ROOT:-unset} IMAGENET_ROOT=$IMAGENET_ROOT TORCH_HOME=$TORCH_HOME CMI_CACHE_DIR=$CMI_CACHE_DIR"
echo "=== partition ${SLURM_JOB_PARTITION:-?} IMAGENET_STAGE=${IMAGENET_STAGE:-none} ${IMAGENET_STAGE_DIR:-}"
nvidia-smi 2>&1 || echo "(nvidia-smi unavailable)"

PREEMPTED=0
CHILD=""
on_usr1() {
  echo "=== $(date -Is) USR1: forwarding to the python process and requeueing"
  PREEMPTED=1
  if [ -n "$CHILD" ]; then
    # `uv run` starts python as its child: signal that child (uv itself would just die on USR1);
    # with PY pointing at a python binary there is no child and the process itself is signalled
    if pgrep -P "$CHILD" >/dev/null 2>&1; then
      pkill -USR1 -P "$CHILD"
    else
      kill -USR1 "$CHILD" 2>/dev/null
    fi
  fi
}
trap on_usr1 USR1

# shellcheck disable=SC2086
$PY $LINE &
CHILD=$!
RC=0
while true; do
  wait "$CHILD"
  RC=$?
  # wait returns >128 when interrupted by the trap; keep waiting while the child is alive
  kill -0 "$CHILD" 2>/dev/null || break
done

echo "=== $(date -Is) exit code $RC"
if [ -n "${IMAGENET_STAGE_DIR:-}" ] && { [ "$IMAGENET_STAGE" = tmpdir ] || [ "$IMAGENET_STAGE" = localscratch ]; }; then
  rm -rf "$IMAGENET_STAGE_DIR"
fi
if [ "$PREEMPTED" = 1 ]; then
  scontrol requeue "${SLURM_JOB_ID}"
  echo "=== requeued ${SLURM_JOB_ID}"
  exit 0
fi
exit "$RC"
