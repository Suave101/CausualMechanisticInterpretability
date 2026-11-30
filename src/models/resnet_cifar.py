# src/models/resnet_cifar.py
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from .base_model import RearrangeableModel

WEIGHT_URLS_18 = [
    "https://ndownloader.figshare.com/files/26676110",
    "https://huggingface.co/buffaX/CIFAR10_ResNet18/resolve/main/pytorch_model.bin"
]


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, self.expansion * planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))  # Fixed: passed 'out' instead of 'x'
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet18CIFAR(RearrangeableModel):
    def __init__(self, num_classes=10, load_pretrained=True):
        super().__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.linear = nn.Linear(512 * BasicBlock.expansion, num_classes)

        if load_pretrained:
            self._load_pretrained_weights()

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes * BasicBlock.expansion
        return nn.Sequential(*layers)

    def _load_pretrained_weights(self):
        state_dict = None
        for url in WEIGHT_URLS_18:
            try:
                print(f"--> Attempting download of CIFAR ResNet-18 weights from:\n    {url}")
                state_dict = torch.hub.load_state_dict_from_url(url, map_location="cpu", progress=True)
                print("--> Download successful!")
                break
            except Exception as e:
                print(f"[Warning] Failed loading from {url} ({e})")

        if state_dict is not None:
            missing, unexpected = self.load_state_dict(state_dict, strict=False)
            print(f"--> Pretrained weights loaded. (Missing: {len(missing)}, Unexpected: {len(unexpected)})")

    def load_state_dict(self, state_dict, strict=True):
        cleaned = {}
        for k, v in state_dict.items():
            nk = k.replace("backbone.", "").replace("model.", "").replace("net.", "").replace("module.", "")
            nk = nk.replace("downsample.", "shortcut.")
            if nk.startswith("fc."):
                nk = nk.replace("fc.", "linear.", 1)
            cleaned[nk] = v
        return super().load_state_dict(cleaned, strict=strict)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

    def get_layer_activations(self, x):
        activations = []
        out = F.relu(self.bn1(self.conv1(x)))
        activations.append(out)
        
        for layer_group in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer_group:
                residual = out
                out = F.relu(block.bn1(block.conv1(out)))
                activations.append(out)
                out = block.bn2(block.conv2(out))
                activations.append(out)
                out = F.relu(out + block.shortcut(residual))
                
        return activations

    def forward_with_ablation(self, x, layer_idx, unit_idx):
        curr_layer = 0

        def ablate_if_match(tensor):
            nonlocal curr_layer
            if curr_layer == layer_idx:
                tensor = tensor.clone()
                if tensor.dim() == 4:
                    tensor[:, unit_idx, :, :] = 0.0
                else:
                    tensor[:, unit_idx] = 0.0
            curr_layer += 1
            return tensor

        out = F.relu(self.bn1(self.conv1(x)))
        out = ablate_if_match(out)

        for layer_group in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer_group:
                residual = out
                out = F.relu(block.bn1(block.conv1(out)))
                out = ablate_if_match(out)
                out = block.bn2(block.conv2(out))
                out = ablate_if_match(out)
                out = F.relu(out + block.shortcut(residual))

        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

    def forward_with_mask(self, x, mask_vector):
        offset = 0

        def apply_layer_mask(tensor):
            nonlocal offset
            c_dim = tensor.shape[1]
            layer_mask = mask_vector[offset : offset + c_dim]
            offset += c_dim
            if tensor.dim() == 4:
                return tensor * layer_mask.view(1, c_dim, 1, 1)
            return tensor * layer_mask.unsqueeze(0)

        out = F.relu(self.bn1(self.conv1(x)))
        out = apply_layer_mask(out)

        for layer_group in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer_group:
                residual = out
                out = F.relu(block.bn1(block.conv1(out)))
                out = apply_layer_mask(out)
                out = block.bn2(block.conv2(out))
                out = apply_layer_mask(out)
                out = F.relu(out + block.shortcut(residual))

        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

    def get_foldable_layers(self):
        """Block conv1 outputs feed the next conv directly. conv2 outputs enter the residual add, and the
        stem output also feeds layer1[0]'s identity shortcut, so neither can be folded into one next conv."""
        return [1 + 2 * b for b in range(8)]

    def get_total_units(self):
        return 64 + (64 + 64) * 2+ (128 + 128) * 2 + (256 + 256) * 2 + (512 + 512) * 2


class ResNet50CIFAR(RearrangeableModel):
    def __init__(self, num_classes=10, load_pretrained=True):
        super().__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        
        self.layer1 = self._make_layer(64, 3, stride=1)
        self.layer2 = self._make_layer(128, 4, stride=2)
        self.layer3 = self._make_layer(256, 6, stride=2)
        self.layer4 = self._make_layer(512, 3, stride=2)
        self.linear = nn.Linear(512 * Bottleneck.expansion, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(Bottleneck(self.in_planes, planes, s))
            self.in_planes = planes * Bottleneck.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

    def get_layer_activations(self, x):
        activations = []
        out = F.relu(self.bn1(self.conv1(x)))
        activations.append(out)
        
        for layer_group in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer_group:
                residual = out
                out = F.relu(block.bn1(block.conv1(out)))
                activations.append(out)
                out = F.relu(block.bn2(block.conv2(out)))
                activations.append(out)
                out = block.bn3(block.conv3(out))
                activations.append(out)
                out = F.relu(out + block.shortcut(residual))
                
        return activations

    def forward_with_ablation(self, x, layer_idx, unit_idx):
        curr_layer = 0

        def ablate_if_match(tensor):
            nonlocal curr_layer
            if curr_layer == layer_idx:
                tensor = tensor.clone()
                if tensor.dim() == 4:
                    tensor[:, unit_idx, :, :] = 0.0
                else:
                    tensor[:, unit_idx] = 0.0
            curr_layer += 1
            return tensor

        out = F.relu(self.bn1(self.conv1(x)))
        out = ablate_if_match(out)

        for layer_group in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer_group:
                residual = out
                out = F.relu(block.bn1(block.conv1(out)))
                out = ablate_if_match(out)
                out = F.relu(block.bn2(block.conv2(out)))
                out = ablate_if_match(out)
                out = block.bn3(block.conv3(out))
                out = ablate_if_match(out)
                out = F.relu(out + block.shortcut(residual))

        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

    def forward_with_mask(self, x, mask_vector):
        offset = 0

        def apply_layer_mask(tensor):
            nonlocal offset
            c_dim = tensor.shape[1]
            layer_mask = mask_vector[offset : offset + c_dim]
            offset += c_dim
            if tensor.dim() == 4:
                return tensor * layer_mask.view(1, c_dim, 1, 1)
            return tensor * layer_mask.unsqueeze(0)

        out = F.relu(self.bn1(self.conv1(x)))
        out = apply_layer_mask(out)

        for layer_group in [self.layer1, self.layer2, self.layer3, self.layer4]:
            for block in layer_group:
                residual = out
                out = F.relu(block.bn1(block.conv1(out)))
                out = apply_layer_mask(out)
                out = F.relu(block.bn2(block.conv2(out)))
                out = apply_layer_mask(out)
                out = block.bn3(block.conv3(out))
                out = apply_layer_mask(out)
                out = F.relu(out + block.shortcut(residual))

        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out

    def get_foldable_layers(self):
        """conv1 and conv2 outputs feed the next conv directly. conv3 outputs enter the residual add, and the
        stem output also feeds layer1[0]'s shortcut conv, so neither can be folded into one next conv."""
        return [1 + 3 * b + k for b in range(16) for k in (0, 1)]

    def get_total_units(self):
        return 64 + (3 * (64+ 64 + 256)) + (4 * (128 + 128 + 512)) + (6 * (256 + 256 + 1024)) + (3 * (512 + 512 + 2048))
