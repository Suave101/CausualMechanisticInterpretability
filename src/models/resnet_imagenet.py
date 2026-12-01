"""
torchvision ImageNet ResNets (IMAGENET1K_V1 weights) behind the HookedModel interface.

Unit layers: the stem conv (after ReLU, before max-pool) and every conv inside every residual block
(BasicBlock: conv1, conv2; Bottleneck: conv1, conv2, conv3), in execution order. Block-internal
outputs are sliceable; the stem and each block's last conv feed the residual stream (coupled).
ResNet-18: 3904 units / 1.82G MACs / 11.7M params; ResNet-50: 22720 units / 4.09G MACs / 25.6M params.

The torchvision model is kept as `self.net` (so its state_dict loads unchanged); the blocks are
light-weight views onto its sub-modules.
"""
import torch
import torch.nn.functional as F
import torchvision.models as tvm
from torchvision.models.resnet import BasicBlock as TVBasicBlock, Bottleneck as TVBottleneck

from .hooked import HookedModel


def _h(hook):
    return hook if hook is not None else (lambda k, t: t)


class _Stem:
    n_layers = 1

    def __init__(self, net):
        self.net = net

    def run(self, x, hook, resume=None):
        n = self.net
        t = resume[1] if resume is not None else _h(hook)(0, n.relu(n.bn1(n.conv1(x))))
        return n.maxpool(t)

    def specs(self):
        return [{"producer": self.net.conv1, "bn": self.net.bn1, "consumers": [], "coupled": True}]


class _Block:
    def __init__(self, blk):
        self.blk = blk
        self.bottleneck = isinstance(blk, TVBottleneck)
        self.n_layers = 3 if self.bottleneck else 2

    def run(self, x, hook, resume=None):
        b, h = self.blk, _h(hook)
        k0 = -1 if resume is None else resume[0]
        convs = [(b.conv1, b.bn1), (b.conv2, b.bn2)] + ([(b.conv3, b.bn3)] if self.bottleneck else [])
        last = len(convs) - 1
        t = x
        for k, (conv, bn) in enumerate(convs):
            if k < k0:
                continue
            if k == k0:
                t = resume[1]
                continue
            t = bn(conv(t))
            if k < last:
                t = F.relu(t)
            t = h(k, t)
        identity = b.downsample(x) if b.downsample is not None else x
        return F.relu(t + identity)

    def specs(self):
        b = self.blk
        convs = [(b.conv1, b.bn1), (b.conv2, b.bn2)] + ([(b.conv3, b.bn3)] if self.bottleneck else [])
        out = []
        for k, (conv, bn) in enumerate(convs):
            internal = k < len(convs) - 1
            out.append({"producer": conv, "bn": bn, "consumers": [convs[k + 1][0]] if internal else [],
                        "coupled": not internal})
        return out


class TorchvisionResNet(HookedModel):
    def __init__(self, variant="resnet50", pretrained=True, num_classes=1000):
        super().__init__()
        ctor = {"resnet18": tvm.resnet18, "resnet34": tvm.resnet34, "resnet50": tvm.resnet50,
                "resnet101": tvm.resnet101}[variant]
        self.net = ctor(weights="IMAGENET1K_V1" if pretrained else None, num_classes=num_classes)
        self.variant = variant
        self._build_blocks()

    def _build_blocks(self):
        n = self.net
        blocks = [_Stem(n)]
        for layer in (n.layer1, n.layer2, n.layer3, n.layer4):
            for blk in layer:
                assert isinstance(blk, (TVBasicBlock, TVBottleneck))
                blocks.append(_Block(blk))
        # plain list on purpose: the parameters are registered once, under self.net
        self.__dict__["blocks"] = blocks

    @property
    def classifier(self):
        return self.net.fc

    def head(self, x):
        return self.net.fc(torch.flatten(self.net.avgpool(x), 1))

    def forward(self, x):
        return self.net(x)


# Backwards-compatible name used by older scripts
def ResNetImageNet(variant="resnet18", pretrained=True):
    return TorchvisionResNet(variant, pretrained=pretrained)
