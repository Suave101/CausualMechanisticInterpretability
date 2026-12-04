"""Name -> constructor for every model the experiment scripts support."""
from src.models.mlp import build_3layer_mlp, build_5layer_mlp
from src.models.resnet_cifar import ResNet18CIFAR, ResNet50CIFAR
from src.models.cifar_extra import VGG16BN, ResNet56

CIFAR_MODELS = ["resnet18", "resnet50", "resnet56", "vgg16"]
MLP_MODELS = ["mlp3", "mlp5"]
# vision transformers (src/models/vit.py): MLP-neuron pruning, ImageNet only
VIT_MODELS = ["vit_b_16", "vit_b_32", "vit_l_16", "deit_t", "deit_s", "deit_b"]
IMAGENET_MODELS = ["tv_resnet18", "tv_resnet50"] + VIT_MODELS
DISPLAY_NAMES = {"resnet18": "ResNet-18", "resnet50": "ResNet-50", "resnet56": "ResNet-56", "vgg16": "VGG-16-BN",
                 "mlp3": "MLP-3", "mlp5": "MLP-5",
                 "tv_resnet18": "ResNet-18 (ImageNet)", "tv_resnet50": "ResNet-50 (ImageNet)",
                 "vit_b_16": "ViT-B/16", "vit_b_32": "ViT-B/32", "vit_l_16": "ViT-L/16",
                 "deit_t": "DeiT-T", "deit_s": "DeiT-S", "deit_b": "DeiT-B"}
DATASET_NAMES = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "uci_digits": "UCI digits", "uci": "UCI digits",
                 "imagenet": "ImageNet-1k"}


def build_model(name, num_classes=10, in_dim=64, pretrained=False):
    """Randomly initialised model; load a teacher state_dict afterwards.
    ImageNet models (tv_*, vit_*) load torchvision IMAGENET1K_V1 weights when pretrained=True (deit_*: the official
    DeiT checkpoints, converted)."""
    if name in VIT_MODELS:
        from src.models.vit import TorchvisionViT
        return TorchvisionViT(name, pretrained=pretrained, num_classes=num_classes)
    if name in IMAGENET_MODELS:
        from src.models.resnet_imagenet import TorchvisionResNet
        return TorchvisionResNet(name[3:], pretrained=pretrained, num_classes=num_classes)
    if name == "resnet18":
        return ResNet18CIFAR(num_classes=num_classes, load_pretrained=False)
    if name == "resnet50":
        return ResNet50CIFAR(num_classes=num_classes, load_pretrained=False)
    if name == "resnet56":
        return ResNet56(num_classes=num_classes)
    if name == "vgg16":
        return VGG16BN(num_classes=num_classes)
    if name == "mlp3":
        return build_3layer_mlp(in_dim=in_dim, num_classes=num_classes)
    if name == "mlp5":
        return build_5layer_mlp(in_dim=in_dim, num_classes=num_classes)
    raise ValueError(f"unknown model {name}")


def default_checkpoint(model_name, dataset, seed, root="checkpoints/v2"):
    """Canonical teacher path: checkpoints/v2/<model>_<dataset>_seed<N>.pth."""
    import os
    return os.path.join(root, f"{model_name}_{dataset}_seed{seed}.pth")
