#!/bin/bash -l
# Read-only probe of the ImageNet-1k layout on AI.Panther (LOGIN node; reads only directory listings and a few
# hundred tar headers, extracts nothing, writes nothing under /shared).
#
#   hpc/imagenet_probe.sh                 # print README, module env, tree, first archive members, the verdict
#   hpc/imagenet_probe.sh --write         # also write hpc/imagenet_layout.env when the layout is usable as is
#   hpc/imagenet_probe.sh --root DIR      # probe another root (e.g. the repacked /shared/scratch/$USER/imagenet_wds)
#   hpc/imagenet_probe.sh --count_val     # also count the val images (reads every val tar header)
#
# Exit code: 0 usable (folder or wds), 3 needs hpc/imagenet_repack.sbatch, 4 unsupported, 2 no access/missing.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=hpc/config.sh
source "$HERE/config.sh"
ROOT_ARG=""
WRITE=0
EXTRA=()
while [ $# -gt 0 ]; do
  case "$1" in
    --root) ROOT_ARG="$2"; shift ;;
    --write) WRITE=1 ;;
    --count_val) EXTRA+=(--count_val) ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "unknown argument $1" >&2; exit 2 ;;
  esac
  shift
done

if [ -z "$ROOT_ARG" ]; then
  echo "== module load $IMAGENET_MODULES"
  before=$(env | sort)
  for m in $IMAGENET_MODULES; do module load "$m" 2>&1 || echo "!! module load $m failed"; done
  echo "== variables set by the module:"
  comm -13 <(echo "$before") <(env | sort) | grep -v -E '^(_|LOADEDMODULES|_LMFILES_|MODULEPATH|__MODULES|BASH_FUNC)' \
    | sed 's/^/   /' || true
  for m in $IMAGENET_MODULES; do module help "$m" 2>&1 | sed 's/^/   | /' | head -40; done
fi
# root: --root, else the module's variable if it set one, else $IMAGENET_ROOT (config.sh / layout env)
ROOT=${ROOT_ARG:-${IMAGENET1K_ROOT:-${IMAGENET_1K_ROOT:-${IMAGENET_ROOT}}}}
echo "== root $ROOT"
if [ ! -r "$ROOT" ] || [ ! -x "$ROOT" ]; then
  ls -ld "$ROOT" 2>&1 | sed 's/^/   /'
  id -Gn | tr ' ' '\n' | grep -q imagenet && echo "   (you are in an imagenet group; log out/in if it was just added)"
fi
for f in README README.md README.txt; do
  if [ -r "$ROOT/$f" ]; then echo "== $ROOT/$f"; sed 's/^/   | /' "$ROOT/$f" | head -120; fi
done

cd "$HERE/.." || exit 1
ARGS=(--root "$ROOT" "${EXTRA[@]}")
[ "$WRITE" = 1 ] && ARGS+=(--write "$HERE/imagenet_layout.env")
# stdlib-only module (no torch import): the venv python if present, else any python3
PYBIN=$PY
[ -x "$PYBIN" ] || PYBIN=$(command -v python3)
"$PYBIN" -m src.utils.imagenet_layout "${ARGS[@]}"
rc=$?
if [ "$rc" = 0 ] && [ "$WRITE" = 0 ]; then
  echo "== rerun with --write to store these values in hpc/imagenet_layout.env"
fi
exit $rc
