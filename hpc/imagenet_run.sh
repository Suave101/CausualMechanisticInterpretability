#!/bin/bash -l
# One driver for the ImageNet runs (LOGIN node):
#
#   hpc/imagenet_run.sh              # 1. probe the layout (stops with instructions if unsupported/unconfigured)
#                                    # 2. print the smoke command (hpc/imagenet_smoke.sh) and its status
#   hpc/imagenet_run.sh --submit     # 3. + submit --phase imagenet --phase seqimagenet (seqimagenet waits for
#                                    #    imagenet, afterok); refuses unless results/imagenet_check.json passed
#   hpc/imagenet_run.sh --submit --dry-run   # print the sbatch commands only
#   hpc/imagenet_run.sh --submit --force     # skip the smoke-pass requirement
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
SUBMIT=0; DRY=(); FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --submit) SUBMIT=1 ;;
    --dry-run) DRY=(--dry-run) ;;
    --force) FORCE=1 ;;
    -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done
# shellcheck source=hpc/config.sh
source "$HERE/config.sh"
cd "$PROJECT_DIR" 2>/dev/null || cd "$HERE/.." || exit 1
LAYOUT="$HERE/imagenet_layout.env"

echo "##### 1. layout"
if [ -f "$LAYOUT" ]; then
  echo "using $LAYOUT:"; sed 's/^/   /' "$LAYOUT"
  bash "$HERE/imagenet_probe.sh" --root "$IMAGENET_ROOT" > /tmp/cmi_probe_$$.log 2>&1
  rc=$?
  tail -n 12 /tmp/cmi_probe_$$.log; rm -f /tmp/cmi_probe_$$.log
  if [ "$rc" != 0 ]; then
    echo "!! the configured root $IMAGENET_ROOT no longer probes as usable (exit $rc). Delete $LAYOUT and rerun."
    exit 1
  fi
elif [ "$IMAGENET_FORMAT" = folder ] || { [ "$IMAGENET_FORMAT" = wds ] && [ -n "$IMAGENET_VAL_PATTERN" ]; }; then
  echo "using hpc/config.sh: IMAGENET_ROOT=$IMAGENET_ROOT FORMAT=$IMAGENET_FORMAT TRAIN=$IMAGENET_TRAIN_PATTERN VAL=$IMAGENET_VAL_PATTERN"
else
  bash "$HERE/imagenet_probe.sh" --write
  rc=$?
  case "$rc" in
    0) echo "layout written to $LAYOUT"
       # shellcheck source=/dev/null
       source "$LAYOUT" ;;
    3) echo
       echo "!! STOP: the dataset must be repacked first (see the sbatch line above), then:"
       echo "     squeue -u $USER                      # wait for cmi_inrepack"
       echo "     tail logs/cmi_inrepack_<jobid>.out   # train/val counts; it writes $LAYOUT"
       echo "     hpc/imagenet_run.sh                  # again"
       exit 3 ;;
    2) echo "!! STOP: no access to the dataset (or wrong root). See hpc/README.md, ImageNet section."; exit 2 ;;
    126|127) echo "!! STOP: could not run hpc/imagenet_probe.sh (exit $rc: not executable or missing). Run: chmod +x hpc/*.sh hpc/*.sbatch"; exit 4 ;;
    *) echo "!! STOP: unsupported layout. Send the probe output above to the maintainer."; exit 4 ;;
  esac
fi

echo
echo "##### 2. weights and smoke test"
bash "$HERE/prefetch_weights.sh" --check || echo "!! run hpc/prefetch_weights.sh first"
CHECK=results/imagenet_check.json
passed=0
if [ -f "$CHECK" ]; then
  if "$PY" - "$CHECK" "$IMAGENET_ROOT" <<'EOF'
import json, sys
c = json.load(open(sys.argv[1]))
ok = c.get("pass") and not c.get("synthetic") and not c.get("limit") and c.get("root") == sys.argv[2]
print(f"{sys.argv[1]}: pass={c.get('pass')} root={c.get('root')} acc={ {k: round(v['top1'], 2) for k, v in c.get('accuracy', {}).items()} }"
      + ("" if ok else "  -> not a passing full-val check of the configured root"))
sys.exit(0 if ok else 1)
EOF
  then passed=1; fi
else
  echo "no $CHECK yet"
fi
echo "smoke command (login node, waits for one gpu2 GPU, < 1 h):"
echo "   hpc/imagenet_smoke.sh"
echo "   = $(bash "$HERE/imagenet_smoke.sh" --print | cut -c1-160)..."

echo
echo "##### 3. submit"
if [ "$SUBMIT" = 0 ]; then
  echo "after the smoke test passes: hpc/imagenet_run.sh --submit   (try --submit --dry-run first)"
  exit 0
fi
if [ "$passed" = 0 ] && [ "$FORCE" = 0 ] && [ ${#DRY[@]} -eq 0 ]; then
  echo "!! refusing to submit: run hpc/imagenet_smoke.sh until $CHECK passes (or add --force)"
  exit 1
fi
bash "$HERE/submit_all.sh" "${DRY[@]}" --phase imagenet --phase seqimagenet
