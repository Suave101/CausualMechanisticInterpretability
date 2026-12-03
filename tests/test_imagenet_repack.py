"""Repacking a tiny fake ILSVRC-2012 layout (train tar of per-class tars, flat val tar, devkit) and an HF-style
compressed layout into WebDataset shards, then reading them back with the suite's shard reader."""
import io
import json
import os
import tarfile

import numpy as np
import scipy.io
from PIL import Image

from src.utils import imagenet_data as ID
from src.utils import imagenet_layout as LAY
from src.utils import imagenet_repack as R

WNIDS = [f"n0{i:07d}" for i in (5, 3, 9, 1, 7)]  # unsorted on purpose
SORTED = sorted(WNIDS)
PER_CLASS = 6
# ILSVRC2012_ID order != sorted wnid order (as in the real devkit)
ILSVRC_ID = {w: i + 1 for i, w in enumerate(WNIDS)}


def _jpeg(seed):
    arr = (np.random.default_rng(seed).random((20, 24, 3)) * 255).astype(np.uint8)
    b = io.BytesIO()
    Image.fromarray(arr).save(b, format="JPEG")
    return b.getvalue()


def _add(tf, name, data):
    ti = tarfile.TarInfo(name)
    ti.size = len(data)
    tf.addfile(ti, io.BytesIO(data))


def _fake_ilsvrc(root):
    os.makedirs(root, exist_ok=True)
    with tarfile.open(os.path.join(root, "ILSVRC2012_img_train.tar"), "w") as outer:
        for c, w in enumerate(WNIDS):
            b = io.BytesIO()
            with tarfile.open(fileobj=b, mode="w") as inner:
                for k in range(PER_CLASS):
                    _add(inner, f"{w}_{k}.JPEG", _jpeg(100 * c + k))
            _add(outer, f"{w}.tar", b.getvalue())
    val_wnid = {}
    with tarfile.open(os.path.join(root, "ILSVRC2012_img_val.tar"), "w") as tf:
        for i in range(10):
            w = WNIDS[i % len(WNIDS)]
            name = f"ILSVRC2012_val_{i + 1:08d}"
            val_wnid[name] = w
            _add(tf, name + ".JPEG", _jpeg(1000 + i))
    # devkit: meta.mat (leaf synsets + one non-leaf) and the ground truth as ILSVRC2012_IDs
    dt = [("ILSVRC2012_ID", "O"), ("WNID", "O"), ("words", "O"), ("gloss", "O"), ("num_children", "O")]
    syn = np.array([(ILSVRC_ID[w], w, "x", "y", 0) for w in WNIDS] + [(99, "n09999999", "root", "z", 5)], dtype=dt)
    mb = io.BytesIO()
    scipy.io.savemat(mb, {"synsets": syn})
    gt = "".join(f"{ILSVRC_ID[val_wnid[f'ILSVRC2012_val_{i + 1:08d}']]}\n" for i in range(10)).encode()
    with tarfile.open(os.path.join(root, "ILSVRC2012_devkit_t12.tar.gz"), "w:gz") as tf:
        _add(tf, "ILSVRC2012_devkit_t12/data/meta.mat", mb.getvalue())
        _add(tf, "ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt", gt)
    return val_wnid


def _fake_hf(root):
    """HF-style compressed archives: train names <wnid>_<k>_<wnid>.JPEG, val names ..._<wnid>.JPEG."""
    os.makedirs(root, exist_ok=True)
    with tarfile.open(os.path.join(root, "train_images_0.tar.gz"), "w:gz") as tf:
        for c, w in enumerate(WNIDS):
            for k in range(PER_CLASS):
                _add(tf, f"{w}_{k}_{w}.JPEG", _jpeg(100 * c + k))
    with tarfile.open(os.path.join(root, "val_images.tar.gz"), "w:gz") as tf:
        for i in range(10):
            _add(tf, f"ILSVRC2012_val_{i + 1:08d}_{WNIDS[i % 5]}.JPEG", _jpeg(1000 + i))
    with open(os.path.join(root, "LOC_synset_mapping.txt"), "w") as f:
        f.write("".join(f"{w} name\n" for w in WNIDS))


def _read_all(out):
    calib, val, info = ID.wds_datasets(out, None, calib_samples=10 ** 6, seed=0)
    return calib, val, info


def test_ilsvrc_full_repack_labels_and_resume(tmp_path):
    src, out = str(tmp_path / "src"), str(tmp_path / "out")
    val_wnid = _fake_ilsvrc(src)
    assert LAY.probe(src)["kind"] == "ilsvrc"
    args = ["--src_root", src, "--out", out, "--train", "ILSVRC2012_img_train.tar",
            "--val", "ILSVRC2012_img_val.tar", "--shard_size", "7"]
    assert R.main(args) == 0  # devkit found automatically
    tr = json.load(open(os.path.join(out, "train", "_COMPLETE.json")))
    va = json.load(open(os.path.join(out, "val", "_COMPLETE.json")))
    assert tr["images"] == 30 and tr["classes"] == 5 and tr["shards"] == 5
    assert va["images"] == 10 and va["classes"] == 5
    assert open(os.path.join(out, "synsets.txt")).read().split() == SORTED
    calib, val, info = _read_all(out)
    assert info["val_images"] == 10 and len(calib) == 30
    # labels = sorted-wnid index (torchvision order); images are the original bytes
    for shard, off, size, label in val.records:
        with tarfile.open(shard) as tf:
            names = {m.offset_data: m.name for m in tf}
        name = names[off].split(".")[0]
        assert label == SORTED.index(val_wnid[name])
    for shard, off, size, label in calib.records:
        with tarfile.open(shard) as tf:
            names = {m.offset_data: m.name for m in tf}
        assert label == SORTED.index(names[off][:9])
    # classes are mixed across shards (the loader's seeded shard order needs that)
    first = [r[3] for r in calib.records if r[0].endswith("train-000000.tar")]
    assert len(set(first)) > 1
    # resume: a deleted shard is rewritten, the rest skipped
    os.remove(os.path.join(out, "train", "train-000002.tar"))
    R.main(args)
    tr2 = json.load(open(os.path.join(out, "train", "_COMPLETE.json")))
    assert tr2["written_now"] == 1 and tr2["skipped_existing"] == 4
    # the probe accepts the repacked output as a wds layout
    p = LAY.probe(out)
    assert p["kind"] == "wds" and p["train_pattern"] == "train/*.tar" and p["val_pattern"] == "val/*.tar"


def test_subset_same_for_ilsvrc_and_compressed_hf(tmp_path):
    a, b = str(tmp_path / "ilsvrc"), str(tmp_path / "hf")
    _fake_ilsvrc(a)
    _fake_hf(b)
    oa, ob = str(tmp_path / "oa"), str(tmp_path / "ob")
    assert R.main(["--src_root", a, "--out", oa, "--split", "train", "--train", "ILSVRC2012_img_train.tar",
                   "--train_subset", "8", "--seed", "3", "--shard_size", "3"]) == 0
    assert R.main(["--src_root", b, "--out", ob, "--split", "train", "--train", "train_images_*.tar.gz",
                   "--train_subset", "8", "--seed", "3", "--shard_size", "3", "--expected_train", "30"]) == 0
    assert LAY.probe(b)["kind"] == "compressed"

    def keys(out):
        plan = json.load(open(os.path.join(out, "train", "_plan.json")))
        return sorted((k.split("_")[0] + "_" + k.split("_")[1], l) for s in plan["shards"] for k, l, _ in s)
    ka, kb = keys(oa), keys(ob)
    assert len(ka) == 8 and ka == kb
    # = the 8 smallest uval() over all 30 names
    allnames = [f"{w}_{k}" for w in WNIDS for k in range(PER_CLASS)]
    want = sorted(allnames, key=lambda n: R.uval(3, n))[:8]
    assert sorted(k for k, _ in ka) == sorted(want)
    assert not os.path.exists(os.path.join(ob, "_stage"))  # staging removed after success
    # HF val: wnid in the file name, no label file needed
    assert R.main(["--src_root", b, "--out", ob, "--split", "val", "--val", "val_images.tar.gz"]) == 0
    _, val, _ = ID.wds_datasets(ob, None, calib_samples=4, seed=0)
    assert sorted(r[3] for r in val.records) == sorted(SORTED.index(WNIDS[i % 5]) for i in range(10))


def test_val_label_files(tmp_path):
    csvp = tmp_path / "LOC_val_solution.csv"
    csvp.write_text("ImageId,PredictionString\nILSVRC2012_val_00000002,n01751748 1 2 3 4 n01751748 5 6 7 8\n")
    lab, w = R.parse_val_labels(str(csvp))
    assert lab == {"ILSVRC2012_val_00000002": "n01751748"} and w is None
    txt = tmp_path / "val.txt"
    txt.write_text("ILSVRC2012_val_00000001.JPEG 65\nILSVRC2012_val_00000003.JPEG n01440764\n")
    lab, _ = R.parse_val_labels(str(txt))
    assert lab == {"ILSVRC2012_val_00000001": 65, "ILSVRC2012_val_00000003": "n01440764"}


def test_missing_val_labels_fails_loudly(tmp_path, capsys):
    src = str(tmp_path / "src")
    _fake_ilsvrc(src)
    os.remove(os.path.join(src, "ILSVRC2012_devkit_t12.tar.gz"))
    rc = R.main(["--src_root", src, "--out", str(tmp_path / "o"), "--split", "val", "--val", "ILSVRC2012_img_val.tar",
                 "--train", "ILSVRC2012_img_train.tar"])
    assert rc == 1 and "without a label" in capsys.readouterr().err


def _fake_aip_shards(root):
    """AI.Panther layout: imagenet-1k/{archives (original ILSVRC tars), shards (wds: train-*.tar, val-*.tar,
    <key>.jpg + <key>.cls), devkit/}. The ready-made shards must win over repacking."""
    _fake_ilsvrc(os.path.join(root, "archives"))
    sd = os.path.join(root, "shards")
    os.makedirs(sd, exist_ok=True)
    rng = np.random.default_rng(0)
    for split, n_shards, per in (("train", 2, 15), ("val", 1, 10)):
        for s in range(n_shards):
            with tarfile.open(os.path.join(sd, f"{split}-{s:06d}.tar"), "w") as tf:
                for k in range(per):
                    key = f"{split}{s}_{k:05d}"
                    _add(tf, key + ".jpg", _jpeg(7000 + 100 * s + k))
                    _add(tf, key + ".cls", str(int(rng.integers(0, 5))).encode())
    with open(os.path.join(sd, "classes.txt"), "w") as f:
        f.write("".join(f"{i} {w}\n" for i, w in enumerate(SORTED)))


def test_probe_prefers_ready_made_shards(tmp_path):
    root = str(tmp_path / "imagenet-1k")
    _fake_aip_shards(root)
    r = LAY.probe(root)
    assert r["kind"] == "wds", (r["kind"], r["notes"])
    assert r["root"] == os.path.join(root, "shards")
    assert r["train_pattern"] and r["val_pattern"]
    env = str(tmp_path / "layout.env")
    assert LAY.main(["--root", root, "--write", env, "--no_tree"]) == 0
    text = open(env).read()
    assert os.path.join(root, "shards") in text and "wds" in text
    calib, val, info = ID.wds_datasets(r["root"], None, calib_samples=10 ** 6, seed=0,
                                       train_patterns=[r["train_pattern"]], val_patterns=[r["val_pattern"]])
    assert len(val) == 10
