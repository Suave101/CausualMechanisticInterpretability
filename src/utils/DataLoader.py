# src/utils/DataLoader.py
"""
Dataset Image Transformations Summary:

1. UCI Digits ('uci_digits'):
   - Train / Val / Test:
     * Min-max scale pixel values to [0.0, 1.0] (division by 16.0).
     * Convert to 1D PyTorch FloatTensor (length 64).

2. CIFAR-10 & CIFAR-100 ('cifar10', 'cifar100'):
   - Train (40k, stratified Subset split of full_train, random_state=42):
     * RandomCrop(32, padding=4)
     * RandomHorizontalFlip()
     * ToTensor() [converts PIL/ndarray to Tensor in range [0.0, 1.0]]
     * Normalize(mean, std)
   - Validation (10k held-out part of full_train) and Test: ToTensor() + Normalize(mean, std), no augmentation
   - mean/std: CIFAR-10 (0.4914, 0.4822, 0.4465) / (0.2023, 0.1994, 0.2010)
               CIFAR-100 (0.5071, 0.4865, 0.4409) / (0.2673, 0.2564, 0.2762)

3. ImageNet-1K ('imagenet1k', get_imagenet):
   - train/val loaders: a seeded subset of ImageFolder(<root>/train) (scores, LSQ statistics, BN recalibration)
   - test loader: ImageFolder(<root>/val), the 50k validation images
   - all without augmentation:
     * Resize(256)
     * CenterCrop(224)
     * ToTensor()
     * Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
"""

import os
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedShuffleSplit
import torchvision
import torchvision.transforms as transforms
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset
import numpy as np

class DataTypes:
    UCI_DIGITS = "uci_digits"
    CIFAR10 = "cifar10"
    CIFAR100 = "cifar100"
    IMAGENET1K = "imagenet1k"

def _torchvision_root(path: str, subdir: str) -> str:
    """torchvision wants the parent of `subdir`. AI.Panther's *_DATA variables point at `subdir` itself
    (e.g. CIFAR100_DATA=/shared/datasets/cifar-100/cifar-100-python), so step up one level in that case."""
    path = path.rstrip("/") or path
    return os.path.dirname(path) if os.path.basename(path) == subdir else path


def resolve_cifar10_root(default_data_dir: str):
    """
    Auto-detects cluster dataset environment variables ($CIFAR10_ROOT or $AIP_DATASETS/cifar-10).
    Falls back to default_data_dir if environment variables are not found.
    """
    # `module load datasets/cifar-10` sets $CIFAR10_ROOT (older AI.Panther docs: $CIFAR10_DATA)
    for var in ("CIFAR10_ROOT", "CIFAR10_DATA"):
        if os.environ.get(var) and os.path.exists(os.environ[var]):
            root = _torchvision_root(os.environ[var], "cifar-10-batches-py")
            print(f"--> [Cluster Dataset] Using ${var}: {root}")
            return root, False
        
    if "AIP_DATASETS" in os.environ:
        aip_cifar_path = os.path.join(os.environ["AIP_DATASETS"], "cifar-10")
        if os.path.exists(aip_cifar_path):
            print(f"--> [Cluster Dataset] Using $AIP_DATASETS path: {aip_cifar_path}")
            return aip_cifar_path, False

    # Fallback to local default path
    return default_data_dir, True


def resolve_cifar100_root(default_data_dir: str):
    """Same as resolve_cifar10_root for CIFAR-100: $CIFAR100_ROOT / $CIFAR100_DATA, then $AIP_DATASETS/cifar-100,
    then data_dir.
    torchvision expects <root>/cifar-100-python; it is downloaded into data_dir only if missing."""
    for var in ("CIFAR100_ROOT", "CIFAR100_DATA"):
        if os.environ.get(var) and os.path.exists(os.environ[var]):
            root = _torchvision_root(os.environ[var], "cifar-100-python")
            print(f"--> [Cluster Dataset] Using ${var}: {root}")
            return root, False
    if "AIP_DATASETS" in os.environ:
        aip_path = os.path.join(os.environ["AIP_DATASETS"], "cifar-100")
        if os.path.exists(os.path.join(aip_path, "cifar-100-python")):
            print(f"--> [Cluster Dataset] Using $AIP_DATASETS path: {aip_path}")
            return aip_path, False
    return default_data_dir, not os.path.exists(os.path.join(default_data_dir, "cifar-100-python"))


# Per-channel normalization. The CIFAR-10 values are the ones every existing teacher was trained with.
CIFAR_NORM = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}
NUM_CLASSES = {"uci_digits": 10, "cifar10": 10, "cifar100": 100, "imagenet1k": 1000}


def _loader_kwargs(seed, num_workers):
    """Seeded shuffling (and per-worker seeds) so a run's data order depends only on `seed`."""
    kw = {"num_workers": num_workers}
    if seed is not None:
        g = torch.Generator()
        g.manual_seed(int(seed))
        kw["generator"] = g
        if num_workers > 0:
            kw["worker_init_fn"] = _seed_worker
    return kw


def _seed_worker(worker_id):
    import random
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def get_dataset(dataset: str, batch_size: int = 128, data_dir: str = "./data", seed=None, num_workers: int = 0):
    """
    Returns (train_loader, val_loader, test_loader, num_classes, input_channels, is_conv)

    seed: if given, the shuffled train loader draws its order from a dedicated torch.Generator seeded
          with it (instead of the global RNG). Splits never depend on it.
    """
    lk = _loader_kwargs(seed, num_workers)
    ek = {"num_workers": num_workers}
    
    if dataset == DataTypes.UCI_DIGITS:
        digits = load_digits()
        X, y = digits.data / 16.0, digits.target
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        X_tr, X_val, y_tr, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42, stratify=y_train)
        
        train_ds = TensorDataset(torch.tensor(X_tr, dtype=torch.float32), torch.tensor(y_tr, dtype=torch.long))
        val_ds = TensorDataset(torch.tensor(X_val, dtype=torch.float32), torch.tensor(y_val, dtype=torch.long))
        test_ds = TensorDataset(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
        
        return (
            DataLoader(train_ds, batch_size=batch_size, shuffle=True, **lk),
            DataLoader(val_ds, batch_size=batch_size, shuffle=False, **ek),
            DataLoader(test_ds, batch_size=batch_size, shuffle=False, **ek),
            10, 64, False
        )
        
    elif dataset in [DataTypes.CIFAR10, DataTypes.CIFAR100]:
        is_c10 = (dataset == DataTypes.CIFAR10)
        ds_cls = torchvision.datasets.CIFAR10 if is_c10 else torchvision.datasets.CIFAR100
        num_classes = 10 if is_c10 else 100
        
        # Auto-resolve cluster paths
        if is_c10:
            effective_root, should_download = resolve_cifar10_root(data_dir)
        else:
            effective_root, should_download = resolve_cifar100_root(data_dir)

        mean, std = CIFAR_NORM[dataset]
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
        
        full_train = ds_cls(root=effective_root, train=True, download=should_download, transform=transform_train)
        test_set = ds_cls(root=effective_root, train=False, download=should_download, transform=transform_test)
        # Validation images must not be augmented: they feed causal scores, fingerprints and BN recalibration.
        val_source = ds_cls(root=effective_root, train=True, download=False, transform=transform_test)
        
        targets = np.array(full_train.targets)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, val_idx = next(sss.split(np.zeros(len(targets)), targets))
        
        return (
            DataLoader(Subset(full_train, train_idx), batch_size=batch_size, shuffle=True, **lk),
            DataLoader(Subset(val_source, val_idx), batch_size=batch_size, shuffle=False, **ek),
            DataLoader(test_set, batch_size=batch_size, shuffle=False, **ek),
            num_classes, 3, True
        )

    elif dataset == DataTypes.IMAGENET1K:
        # Calibration subset of train (train/val loaders) and the 50k validation set (test loader)
        return get_imagenet(os.path.join(data_dir, "imagenet"), batch_size=batch_size, seed=seed or 0,
                            num_workers=num_workers)

    else:
        raise ValueError(f"Unknown dataset: {dataset}")


def get_synthetic_dataset(dataset: str, batch_size: int = 32, n_train: int = 256, n_val: int = 128,
                          n_test: int = 128, seed: int = 0):
    """
    Random tensors with the shape and class count of `dataset`, same return tuple as get_dataset.
    For CPU smoke tests of code paths whose real data is not available locally (e.g. CIFAR-100);
    never use for reported numbers.
    """
    g = torch.Generator().manual_seed(seed)
    num_classes = NUM_CLASSES[dataset]
    shape = (64,) if dataset == DataTypes.UCI_DIGITS else (3, 32, 32)

    def make(n):
        return TensorDataset(torch.randn(n, *shape, generator=g), torch.randint(0, num_classes, (n,), generator=g))

    lk = _loader_kwargs(seed, 0)
    return (
        DataLoader(make(n_train), batch_size=batch_size, shuffle=True, **lk),
        DataLoader(make(n_val), batch_size=batch_size, shuffle=False),
        DataLoader(make(n_test), batch_size=batch_size, shuffle=False),
        num_classes, shape[0], dataset != DataTypes.UCI_DIGITS,
    )


IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def imagenet_eval_transform(interpolation="bilinear"):
    """Resize 256 / center crop 224; interpolation "bicubic" for DeiT (its reference evaluation transform)."""
    mode = {"bilinear": transforms.InterpolationMode.BILINEAR, "bicubic": transforms.InterpolationMode.BICUBIC}[interpolation]
    return transforms.Compose([transforms.Resize(256, interpolation=mode), transforms.CenterCrop(224), transforms.ToTensor(),
                               transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


def get_imagenet(root, calib_samples=4096, seed=0, batch_size=128, eval_batch_size=256, num_workers=8,
                 fmt="auto", train_pattern=None, val_pattern=None, index_dir=None, stage_dir=None,
                 interpolation="bilinear", nested=False):
    """
    (calib_loader_shuffled, calib_loader, val_loader, 1000, 3, True).
    fmt: "folder" (ImageFolder train/ val/), "wds" (tar shards, see src/utils/imagenet_data.py) or "auto".
    The calibration set is `calib_samples` images of <root>/train drawn with numpy seed `seed` (the same
    indices on every machine for the same directory listing); it feeds causal scores, LSQ statistics,
    sensitivity profiles and BN recalibration. Evaluation uses all of <root>/val (ImageFolder layout:
    one sub-directory per class; run the usual valprep script first if val/ is flat).
    nested=True (--calib_total): the subset is the first `calib_samples` images of one seeded permutation, kept in
    permutation order (not sorted), so its first N images are the N-image subset of the same seed for every N
    (nested). Default False: the original rng.choice + sort selection (existing results reproduce).
    """
    tf = imagenet_eval_transform(interpolation)
    from src.utils import imagenet_data as ID
    fmt = ID.detect_format(root) if fmt == "auto" else fmt
    kw = dict(num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0)
    g = torch.Generator()
    g.manual_seed(int(seed))
    if fmt == "wds":
        calib, val, info = ID.wds_datasets(root, tf, calib_samples, seed, nested=nested,
                                           train_patterns=[train_pattern] if train_pattern else None,
                                           val_patterns=[val_pattern] if val_pattern else None,
                                           index_dir=index_dir, stage_dir=stage_dir)
        print(f"--> ImageNet tar shards under {root}: {info}")
        if info["val_images"] != 50000:
            print(f"WARNING: {info['val_images']} validation images (expected 50000)")
        return (DataLoader(calib, batch_size=batch_size, shuffle=True, generator=g, **kw),
                DataLoader(calib, batch_size=batch_size, shuffle=False, **kw),
                DataLoader(val, batch_size=eval_batch_size, shuffle=False, **kw),
                1000, 3, True)
    train = torchvision.datasets.ImageFolder(os.path.join(root, "train"), transform=tf)
    val = torchvision.datasets.ImageFolder(os.path.join(root, "val"), transform=tf)
    if len(val.classes) != 1000 or len(train.classes) != 1000:
        raise RuntimeError(f"expected 1000 class folders in {root}/train and {root}/val, found "
                           f"{len(train.classes)} / {len(val.classes)}")
    if nested:
        idx = np.random.default_rng(seed).permutation(len(train))[:min(calib_samples, len(train))]
    else:
        idx = np.sort(np.random.default_rng(seed).choice(len(train), size=min(calib_samples, len(train)), replace=False))
    calib = Subset(train, idx.tolist())
    return (DataLoader(calib, batch_size=batch_size, shuffle=True, generator=g, **kw),
            DataLoader(calib, batch_size=batch_size, shuffle=False, **kw),
            DataLoader(val, batch_size=eval_batch_size, shuffle=False, **kw),
            1000, 3, True)


def get_fake_imagenet(batch_size=8, n_calib=32, n_val=16, seed=0, size=224):
    """Random 224x224 tensors with 1000 classes, same tuple as get_imagenet (CPU smoke tests only)."""
    g = torch.Generator().manual_seed(seed)

    def make(n):
        return TensorDataset(torch.randn(n, 3, size, size, generator=g), torch.randint(0, 1000, (n,), generator=g))
    calib = make(n_calib)
    return (DataLoader(calib, batch_size=batch_size, shuffle=True, **_loader_kwargs(seed, 0)),
            DataLoader(calib, batch_size=batch_size, shuffle=False),
            DataLoader(make(n_val), batch_size=batch_size, shuffle=False),
            1000, 3, True)
