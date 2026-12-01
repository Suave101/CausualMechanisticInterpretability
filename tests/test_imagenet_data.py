import io
import os
import tarfile

import numpy as np
from PIL import Image

from src.utils import imagenet_data as ID
from src.utils.DataLoader import get_imagenet, resolve_cifar10_root, resolve_cifar100_root


def _jpeg(seed):
    arr = (np.random.default_rng(seed).random((40, 50, 3)) * 255).astype(np.uint8)
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="JPEG")
    return b.getvalue()


def _add(tf, name, data):
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


def _make_shards(root, split, n_shards, per_shard, wnid_labels=False):
    os.makedirs(os.path.join(root, split), exist_ok=True)
    k = 0
    for s in range(n_shards):
        with tarfile.open(os.path.join(root, split, f"{split}-{s:04d}.tar"), "w") as tf:
            for _ in range(per_shard):
                label = k % 7
                if wnid_labels:
                    _add(tf, f"n{label:08d}/img{k:06d}.JPEG", _jpeg(k))
                else:
                    _add(tf, f"{k:08d}.jpg", _jpeg(k))
                    _add(tf, f"{k:08d}.cls", str(label).encode())
                k += 1


def test_wds_shards_calibration_and_val(tmp_path):
    root = str(tmp_path / "imagenet-1k")
    _make_shards(root, "train", 6, 10)
    _make_shards(root, "val", 2, 8)
    assert ID.detect_format(root) == "wds"
    stage = str(tmp_path / "stage")
    calib, val, info = ID.wds_datasets(root, None, calib_samples=12, seed=3, index_dir=str(tmp_path / "idx"),
                                       stage_dir=stage)
    assert len(calib) == 12 and len(val) == 16 and info["train_shards_indexed"] < 6
    img, label = val[5]
    assert img.size == (50, 40) and label == 5 % 7
    assert all(r[0].startswith(stage) for r in val.records)
    # same seed -> same subset (also from the cached index); different seed -> different subset
    c2, _, _ = ID.wds_datasets(root, None, calib_samples=12, seed=3, index_dir=str(tmp_path / "idx"))
    c3, _, _ = ID.wds_datasets(root, None, calib_samples=12, seed=4, index_dir=str(tmp_path / "idx"))
    key = lambda d: [(os.path.basename(r[0]).split("__")[-1], r[1]) for r in d.records]
    assert key(calib) == key(c2) and key(calib) != key(c3)


def test_wds_wnid_labels_and_loader(tmp_path):
    root = str(tmp_path / "in")
    _make_shards(root, "train", 2, 6, wnid_labels=True)
    _make_shards(root, "val", 1, 6, wnid_labels=True)
    with open(os.path.join(root, "LOC_synset_mapping.txt"), "w") as f:
        f.write("\n".join(f"n{i:08d} class{i}" for i in range(7)) + "\n")
    tr, cal, va, nc, _, _ = get_imagenet(root, calib_samples=4, seed=0, batch_size=2, eval_batch_size=3,
                                         num_workers=0, fmt="auto", index_dir=str(tmp_path / "idx"))
    x, y = next(iter(va))
    assert x.shape == (3, 3, 224, 224) and y.tolist() == [0, 1, 2] and nc == 1000
    assert len(cal.dataset) == 4


def test_cifar_env_roots(tmp_path, monkeypatch):
    for v in ("CIFAR10_ROOT", "CIFAR10_DATA", "CIFAR100_ROOT", "CIFAR100_DATA", "AIP_DATASETS"):
        monkeypatch.delenv(v, raising=False)
    monkeypatch.setenv("CIFAR10_DATA", str(tmp_path))
    assert resolve_cifar10_root("./data") == (str(tmp_path), False)
    monkeypatch.setenv("CIFAR100_DATA", str(tmp_path))
    assert resolve_cifar100_root("./data") == (str(tmp_path), False)
    monkeypatch.delenv("CIFAR100_DATA")
    (tmp_path / "cifar-100" / "cifar-100-python").mkdir(parents=True)
    monkeypatch.setenv("AIP_DATASETS", str(tmp_path))
    assert resolve_cifar100_root("./data") == (str(tmp_path / "cifar-100"), False)


def test_cifar_data_var_may_point_at_batches_dir(tmp_path, monkeypatch):
    """AI.Panther sets CIFAR100_DATA=<root>/cifar-100-python; torchvision needs <root>."""
    from src.utils.DataLoader import resolve_cifar10_root, resolve_cifar100_root
    for v in ("CIFAR10_ROOT", "CIFAR10_DATA", "CIFAR100_ROOT", "CIFAR100_DATA", "AIP_DATASETS"):
        monkeypatch.delenv(v, raising=False)
    (tmp_path / "cifar-100-python").mkdir()
    (tmp_path / "cifar-10-batches-py").mkdir()
    monkeypatch.setenv("CIFAR100_DATA", str(tmp_path / "cifar-100-python") + "/")
    assert resolve_cifar100_root("unused") == (str(tmp_path), False)
    monkeypatch.setenv("CIFAR10_DATA", str(tmp_path / "cifar-10-batches-py"))
    assert resolve_cifar10_root("unused") == (str(tmp_path), False)
