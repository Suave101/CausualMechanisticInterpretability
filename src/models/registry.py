"""Name -> constructor for every model the experiment scripts support."""
from src.models.mlp import build_3layer_mlp, build_5layer_mlp
from src.models.resnet_cifar import ResNet18CIFAR, ResNet50CIFAR

CIFAR_MODELS = ["resnet18", "resnet50"]
MLP_MODELS = ["mlp3", "mlp5"]
DISPLAY_NAMES = {"resnet18": "ResNet-18", "resnet50": "ResNet-50", "mlp3": "MLP-3", "mlp5": "MLP-5"}
DATASET_NAMES = {"cifar10": "CIFAR-10", "cifar100": "CIFAR-100", "uci_digits": "UCI digits", "uci": "UCI digits"}


def build_model(name, num_classes=10, in_dim=64):
    """Randomly initialised model; load a teacher state_dict afterwards."""
    if name == "resnet18":
        return ResNet18CIFAR(num_classes=num_classes, load_pretrained=False)
    if name == "resnet50":
        return ResNet50CIFAR(num_classes=num_classes, load_pretrained=False)
    if name == "mlp3":
        return build_3layer_mlp(in_dim=in_dim, num_classes=num_classes)
    if name == "mlp5":
        return build_5layer_mlp(in_dim=in_dim, num_classes=num_classes)
    raise ValueError(f"unknown model {name}")


def default_checkpoint(model_name, dataset, seed, root="checkpoints/v2"):
    """Canonical teacher path: checkpoints/v2/<model>_<dataset>_seed<N>.pth."""
    import os
    return os.path.join(root, f"{model_name}_{dataset}_seed{seed}.pth")
