#!/bin/bash -l
# Submit the experiment phases as Slurm job arrays (one array task per plan line).
#
#   hpc/submit_all.sh --dry-run                 # print every sbatch command, submit nothing
#   hpc/submit_all.sh                           # all phases; suites wait for the teachers (afterok)
#   (a phase is required; --all submits every default phase in PHASES)
#   hpc/submit_all.sh --phase teachers          # a single phase (repeatable: --phase main --phase baselines)
#   hpc/submit_all.sh --phase main --after 12345   # make a phase wait for an existing job (afterok)
#   hpc/submit_all.sh --phase main --lines 1-3  # only these plan lines (array range syntax)
#
# Phases and their plan files: hpc/plans/<phase>.txt (regenerate with hpc/make_plans.py).
# Per phase (hpc/config.sh): TIME_/MEM_/CPUS_<phase>, and optionally PARTITION_<phase>, MAXPAR_<phase>, STAGE_<phase>
# (ImageNet shard staging: "" | tmpdir | localscratch), REQUIRE_CLEAN_<phase> (refuse a dirty tree);
# the gres type comes from GRES_TYPE_<partition>.
# Dependencies between phases come from DEPENDS_<phase> in hpc/config.sh, applied only to phases
# submitted in the same call; --after adds an explicit dependency to every phase submitted.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=hpc/config.sh
source "$HERE/config.sh"
DRY=0
ALL=0
SELECTED=()
AFTER=""
LINE_RANGE=""   # not LINES: bash overwrites $LINES with the terminal height
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --phase) SELECTED+=("$2"); shift ;;
    --after) AFTER="$2"; shift ;;
    --lines) LINE_RANGE="$2"; shift ;;
    --all) ALL=1 ;;
    -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
if [ ${#SELECTED[@]} -eq 0 ]; then
  # Guard: with no --phase this used to resubmit every default phase (teachers, main, baselines, ...).
  # That silently reran finished work on 2026-12-15 (logs/cmi_*_3413xx). Require an explicit choice.
  if [ "${ALL:-0}" != 1 ]; then
    echo "No --phase given. Pass one or more --phase NAME (see explore_results/CAMPAIGN_WINTER.md)," >&2
    echo "or --all to submit every default phase in PHASES: $PHASES" >&2
    exit 2
  fi
  read -r -a SELECTED <<< "$PHASES"
fi

cd "$PROJECT_DIR" 2>/dev/null || { [ "$DRY" = 1 ] && cd "$HERE/.."; } || { echo "PROJECT_DIR $PROJECT_DIR not found" >&2; exit 1; }
mkdir -p logs

declare -A JOBID
for phase in "${SELECTED[@]}"; do
  # partition, gres type, throttle and staging of this phase (defaults: the global settings)
  pvar="PARTITION_$phase"; part=${!pvar:-$PARTITION}
  case "$part" in
    *,*) gtype="" ;;   # gres type names differ between partitions, so a multi-partition submit asks for any GPU
    *) gvar="GRES_TYPE_$part"
       if [ -n "${!gvar+x}" ]; then gtype=${!gvar}
       elif [ "$part" = "$PARTITION" ]; then gtype=$GPU_TYPE
       else gtype=""; fi ;;
  esac
  mpvar="MAXPAR_$phase"; maxpar=${!mpvar:-$MAX_PARALLEL}
  svar="STAGE_$phase"; stage=${!svar-$IMAGENET_STAGE}
  if [ "$stage" = localscratch ] && [[ ",$part," != *",h200,"* && ",$part," != *",h200_mig,"* ]]; then
    echo "$phase: STAGE=localscratch needs an h200 partition (got $part)" >&2; exit 1
  fi
  rcvar="REQUIRE_CLEAN_$phase"; require_clean=${!rcvar:-0}
  if [ "$require_clean" = 1 ]; then
    dirty=$(git status --porcelain --untracked-files=no -- . ':(exclude)results' ':(exclude)logs' 2>/dev/null || true)
    if [ -n "$dirty" ]; then
      echo "$phase: REQUIRE_CLEAN=1 but tracked files differ from HEAD (commit, tag e.g. campaign-w1, then submit):" >&2
      echo "$dirty" >&2
      [ "$DRY" = 1 ] || exit 1
      echo "$phase: (dry run: continuing; a real submit stops here)" >&2
    fi
  fi
  plan="hpc/plans/${phase}.txt"
  [ -f "$plan" ] || { echo "no plan file $plan" >&2; exit 1; }
  n=$(grep -c . "$plan" || true)
  [ "$n" -gt 0 ] || { echo "skip $phase: empty plan"; continue; }
  if [ "$n" -ge "$MAX_ARRAY_SIZE" ]; then
    echo "$plan has $n lines; MaxArraySize=$MAX_ARRAY_SIZE allows indices up to $((MAX_ARRAY_SIZE - 1)). Split the plan." >&2
    exit 1
  fi
  range=${LINE_RANGE:-1-$n}
  tvar="TIME_$phase"; mvar="MEM_$phase"; cvar="CPUS_$phase"; dvar="DEPENDS_$phase"
  deps=()
  for d in ${!dvar:-}; do
    [ -n "${JOBID[$d]:-}" ] && deps+=("${JOBID[$d]}")
  done
  [ -n "$AFTER" ] && deps+=("$AFTER")
  for v in "$tvar" "$mvar" "$cvar"; do
    [ -n "${!v:-}" ] || { echo "$phase: $v is not set in hpc/config.sh" >&2; exit 1; }
  done
  args=(--parsable --job-name="cmi_${phase}" --array="${range}%${maxpar}"
        --partition="$part" --time="${!tvar}" --mem="${!mvar}" --cpus-per-task="${!cvar}"
        --gres="gpu:${gtype:+${gtype}:}${GPUS_PER_TASK}" --output="logs/%x_%A_%a.out"
        --export="ALL,PLAN=${plan},PROJECT_DIR=${PROJECT_DIR},IMAGENET_STAGE=${stage},REQUIRE_CLEAN=${require_clean}")
  [ "$USE_REQUEUE" = 1 ] && args+=(--requeue --signal=B:USR1@300)
  [ -n "$ACCOUNT" ] && args+=(--account="$ACCOUNT")
  [ -n "$QOS" ] && args+=(--qos="$QOS")
  [ -n "$NODELIST" ] && args+=(--nodelist="$NODELIST")
  [ -n "$MAIL" ] && args+=(--mail-user="$MAIL" --mail-type=END,FAIL)
  if [ ${#deps[@]} -gt 0 ]; then
    args+=(--dependency="afterok:$(IFS=:; echo "${deps[*]}")")
  fi
  if [ "$DRY" = 1 ]; then
    echo "sbatch ${args[*]} hpc/run_array.sbatch    # $phase: $n plan lines"
    JOBID[$phase]="DRY_${phase}"
  else
    jid=$(sbatch "${args[@]}" hpc/run_array.sbatch)
    jid=${jid%%;*}
    JOBID[$phase]=$jid
    echo "$phase: job $jid ($n tasks, range $range, partition $part)"
  fi
done
[ "$DRY" = 1 ] && echo "(dry run: nothing submitted)"
exit 0
