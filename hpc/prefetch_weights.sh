#!/bin/bash -l
# Download the torchvision ImageNet weights into $TORCH_HOME (from hpc/config.sh) on the LOGIN node. Compute nodes
# do have internet (confirmed 2026-12-01), but prefetching once avoids 7 array tasks racing to write the same file.
# Small (~150 MB) and download-only, so it is fine on the login node.
#
#   hpc/prefetch_weights.sh            # resnet18 + resnet50 IMAGENET1K_V1
#   hpc/prefetch_weights.sh --check    # only verify the files are present
#   hpc/prefetch_weights.sh --vit      # also the vision transformers of the vit / vitseq phases (~0.8 GB):
#                                      # official DeiT-T/S/B checkpoints (dl.fbaipublicfiles.com) + ViT-B/16
#   hpc/prefetch_weights.sh --vit --check
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=hpc/config.sh
source "$HERE/config.sh"
unset UV_OFFLINE   # this script is the one place that downloads
mkdir -p "$TORCH_HOME/hub/checkpoints"
FILES="resnet18-f37072fd.pth resnet50-0676ba61.pth"
CHECK=0; VIT=0
for a in "$@"; do
  case "$a" in
    --check) CHECK=1 ;;
    --vit) VIT=1 ;;
    *) echo "unknown argument $a" >&2; exit 2 ;;
  esac
done
VIT_FILES="deit_tiny_patch16_224-a1311bcf.pth deit_small_patch16_224-cd65a155.pth deit_base_patch16_224-b5f2ef4d.pth vit_b_16-c867db91.pth"
[ "$VIT" = 1 ] && FILES="$FILES $VIT_FILES"

if [ "$CHECK" = 0 ]; then
  "$PY" - <<'EOF'
import torchvision.models as m
for name, ctor in (("resnet18", m.resnet18), ("resnet50", m.resnet50)):
    ctor(weights="IMAGENET1K_V1")
    print("cached", name)
EOF
  if [ "$VIT" = 1 ]; then
    (cd "$PROJECT_DIR" && "$PY" - <<'EOF'
import torch, torchvision.models as m
from src.models.vit import DEIT_URLS
for name, url in DEIT_URLS.items():
    torch.hub.load_state_dict_from_url(url, map_location="cpu", check_hash=True)
    print("cached", name)
m.vit_b_16(weights="IMAGENET1K_V1")
print("cached vit_b_16")
EOF
    )
  fi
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
