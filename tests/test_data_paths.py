import argparse
import importlib.util
import os

import torch

from src.utils.DataLoader import CIFAR_NORM, get_synthetic_dataset
from src.models.registry import default_checkpoint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _suite():
    spec = importlib.util.spec_from_file_location("suite", os.path.join(ROOT, "experiments", "experiment_restructuring_suite.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cifar_normalization_constants():
    # CIFAR-10 values are frozen: every v2 teacher was trained with them
    assert CIFAR_NORM["cifar10"] == ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    assert CIFAR_NORM["cifar100"] == ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762))


def test_synthetic_cifar100_shape():
    tr, va, te, nc, cin, conv = get_synthetic_dataset("cifar100", batch_size=8)
    x, y = next(iter(tr))
    assert nc == 100 and cin == 3 and conv and x.shape == (8, 3, 32, 32) and int(y.max()) < 100


def test_names_include_model_dataset_seed():
    assert default_checkpoint("resnet56", "cifar100", 3) == os.path.join("checkpoints/v2", "resnet56_cifar100_seed3.pth")
    suite = _suite()
    args = suite.build_parser().parse_args(["--model", "vgg16", "--dataset", "cifar100", "--seed", "2"])
    tag, ckpt, out_dir, cache_dir = suite.resolve_paths(args)
    assert tag == "vgg16_cifar100_seed2"
    assert ckpt.endswith("vgg16_cifar100_seed2.pth")
    assert out_dir.endswith("vgg16_cifar100_seed2")
    assert isinstance(args, argparse.Namespace)


def test_file_digest_changes_with_content(tmp_path):
    from src.utils.repro import file_digest
    p = tmp_path / "a.pth"
    torch.save({"w": torch.zeros(3)}, p)
    d1 = file_digest(str(p))
    torch.save({"w": torch.ones(3)}, p)
    assert file_digest(str(p)) != d1
