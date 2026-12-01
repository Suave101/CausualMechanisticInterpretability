"""
Standard CIFAR pruning benchmarks (HRank, CHIP, DepGraph, Chee et al. 2022 all report these):

* VGG16BN: 13 conv3x3-BN-ReLU layers (64,64,M,128,128,M,256x3,M,512x3,M,512x3,M) and one Linear(512,
  num_classes) classifier (the "kuangliu" CIFAR VGG; no hidden FC layers, no dropout).
  4224 conv channels, ~14.7M params, ~313M MACs at 32x32. Every conv layer is sliceable.
* ResNet56: 3 stages x 9 basic blocks, widths 16/32/64, option-A (parameter-free, zero-padding)
  shortcuts as in He et al. 2016 and the HRank/CHIP ResNet-56. 2032 channels, ~0.85M params, ~125M MACs.
  Block-internal channels (conv1 outputs) are sliceable; the stem and conv2 outputs live on the residual
  stream (coupled by the adds).
"""
import torch.nn as nn
import torch.nn.functional as F

from .hooked import HookedModel, ConvUnit, BasicBlockA

VGG16_CFG = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]


class VGG16BN(HookedModel):
    def __init__(self, num_classes=10, cfg=None):
        super().__init__()
        cfg = cfg or VGG16_CFG
        blocks, cin = [], 3
        for i, v in enumerate(cfg):
            if v == "M":
                continue
            pool = i + 1 < len(cfg) and cfg[i + 1] == "M"
            blocks.append(ConvUnit(cin, v, pool=pool))
            cin = v
        self.blocks = nn.ModuleList(blocks)
        self.classifier = nn.Linear(cin, num_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def head(self, x):
        # five max-pools take 32x32 to 1x1; the average pool keeps other input sizes working
        return self.classifier(F.adaptive_avg_pool2d(x, 1).flatten(1))

    def finalize_specs(self, specs):
        for l, s in enumerate(specs):
            s["consumers"] = [specs[l + 1]["producer"]] if l + 1 < len(specs) else [self.classifier]
        return specs


class ResNet56(HookedModel):
    def __init__(self, num_classes=10, depth=56, widths=(16, 32, 64)):
        super().__init__()
        assert (depth - 2) % 6 == 0
        n = (depth - 2) // 6
        blocks = [ConvUnit(3, widths[0])]
        cin = widths[0]
        for s, w in enumerate(widths):
            for i in range(n):
                stride = 2 if (s > 0 and i == 0) else 1
                blocks.append(BasicBlockA(cin, w, stride))
                cin = w
        self.blocks = nn.ModuleList(blocks)
        self.classifier = nn.Linear(cin, num_classes)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight)

    def head(self, x):
        return self.classifier(F.adaptive_avg_pool2d(x, 1).flatten(1))

    def finalize_specs(self, specs):
        specs[0] = dict(specs[0], coupled=True)  # stem output is the first residual-stream tensor
        return specs
