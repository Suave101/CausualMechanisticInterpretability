#!/bin/bash -l
# Download the torchvision ImageNet weights into $TORCH_HOME (from hpc/config.sh) on the LOGIN node. Compute nodes
# do have internet (confirmed 2026-12-01), but prefetching once avoids 7 array tasks racing to write the same file.
# Small (~150 MB) and download-only, so it is fine on the login node.
#
#   hpc/prefetch_weights.sh            # resnet18 + resnet50 IMAGENET1K_V1
#   hpc/prefetch_weights.sh --check    # only verify the files are present
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=hpc/config.sh
source "$HERE/config.sh"
unset UV_OFFLINE   # this script is the one place that downloads
mkdir -p "$TORCH_HOME/hub/checkpoints"
FILES="resnet18-f37072fd.pth resnet50-0676ba61.pth"

if [ "${1:-}" != "--check" ]; then
  "$PY" - <<'EOF'
import torchvision.models as m
for name, ctor in (("resnet18", m.resnet18), ("resnet50", m.resnet50)):
    ctor(weights="IMAGENET1K_V1")
    print("cached", name)
EOF
fi
missing=0
for f in $FILES; do
  if [ -s "$TORCH_HOME/hub/checkpoints/$f" ]; then
    echo "ok      $TORCH_HOME/hub/checkpoints/$f"
  else
    echo "MISSING $TORCH_HOME/hub/checkpoints/$f"; missing=1
  fi
done
exit $missing
