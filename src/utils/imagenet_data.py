"""
ImageNet-1k readers for two on-disk layouts (no extra dependency):

  folder  torchvision ImageFolder: <root>/train/<wnid>/*.JPEG and <root>/val/<wnid>/*.JPEG
  wds     WebDataset-style tar shards: each sample is a group of members sharing a key
          (<key>.jpg|.jpeg|.JPEG|.png + <key>.cls|.txt|.json label); read with Python's tarfile.
          Shards are found with glob patterns relative to the root (--imagenet_train_pattern /
          --imagenet_val_pattern; defaults try the common names). The label is the integer in .cls/.txt
          (or "label"/"cls" in .json); if no label member exists, a WordNet id (nXXXXXXXX) in the member path
          is mapped through the sorted synset list (= torchvision class order).

AI.Panther stages ImageNet at /shared/datasets/imagenet-1k as archives/shards that must not be extracted
onto /shared. The exact shard layout is unknown until access is granted, so the format and patterns are
options; see hpc/README.md ("confirm layout first").

Shard indexing reads only tar headers. For the calibration subset only as many train shards as needed are
indexed (in a seed-determined order), so building a 4096-image subset does not scan all 1.28M images.
Indexes are cached as JSON (--imagenet_index_dir, default next to the cache). An optional stage directory
(--imagenet_stage_dir, e.g. $TMPDIR or /localscratch/$USER) receives copies of the shards actually used.
"""
import glob
import io
import json
import os
import re
import shutil
import tarfile

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
LABEL_EXT = (".cls", ".txt", ".json")
WNID = re.compile(r"n\d{8}")
DEFAULT_TRAIN_PATTERNS = ["train/*.tar", "*train*.tar", "train-*.tar", "shards/train/*.tar"]
DEFAULT_VAL_PATTERNS = ["val/*.tar", "validation/*.tar", "*val*.tar", "shards/val/*.tar"]


def detect_format(root):
    if os.path.isdir(os.path.join(root, "train")) and os.path.isdir(os.path.join(root, "val")) and \
            any(os.path.isdir(p) for p in glob.glob(os.path.join(root, "val", "n*"))[:1]):
        return "folder"
    return "wds"


def find_shards(root, patterns):
    for pat in patterns:
        hits = sorted(glob.glob(os.path.join(root, pat)))
        if hits:
            return hits
    raise FileNotFoundError(f"no tar shards under {root} matching any of {patterns}; "
                            "set --imagenet_train_pattern/--imagenet_val_pattern")


def _split_key(name):
    base = os.path.basename(name)
    stem, dot, ext = base.partition(".")
    return os.path.join(os.path.dirname(name), stem), "." + ext.lower() if dot else ""


def index_shard(path, synsets=None):
    """[(member offset, size, label)] for every image in one tar shard (headers only)."""
    groups = {}
    with tarfile.open(path, "r:") as tf:
        for m in tf:
            if not m.isfile():
                continue
            key, ext = _split_key(m.name)
            g = groups.setdefault(key, {})
            if ext in IMG_EXT:
                g["img"] = (m.offset_data, m.size, m.name)
            elif ext in LABEL_EXT:
                g["lab"] = (ext, tf.extractfile(m).read())
    out = []
    for key, g in groups.items():
        if "img" not in g:
            continue
        label = None
        if "lab" in g:
            ext, raw = g["lab"]
            txt = raw.decode("utf-8", "replace").strip()
            if ext == ".json":
                d = json.loads(txt)
                label = int(d.get("label", d.get("cls")))
            else:
                label = int(txt.split()[0])
        elif synsets is not None:
            w = WNID.search(g["img"][2])
            if w and w.group(0) in synsets:
                label = synsets[w.group(0)]
        if label is None:
            raise ValueError(f"{path}: no label for sample {key} (no .cls/.txt/.json member and no wnid in the path)")
        out.append((g["img"][0], g["img"][1], label))
    return out


def load_synsets(root):
    """wnid -> index from LOC_synset_mapping.txt / synsets.txt if present (sorted wnids = torchvision order)."""
    for name in ("LOC_synset_mapping.txt", "synsets.txt", "imagenet_synsets.txt"):
        p = os.path.join(root, name)
        if os.path.exists(p):
            wnids = sorted(line.split()[0] for line in open(p) if line.strip())
            return {w: i for i, w in enumerate(wnids)}
    return None


class TarShardImages(Dataset):
    """Map-style dataset over (shard, offset, size, label) records; one open file per shard per worker."""

    def __init__(self, records, transform=None):
        self.records = records
        self.transform = transform
        self._fh = {}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        shard, off, size, label = self.records[i]
        fh = self._fh.get(shard)
        if fh is None:
            fh = self._fh[shard] = open(shard, "rb")
        fh.seek(off)
        img = Image.open(io.BytesIO(fh.read(size))).convert("RGB")
        return (self.transform(img) if self.transform else img), label

    def __getstate__(self):  # DataLoader workers get fresh file handles
        d = dict(self.__dict__)
        d["_fh"] = {}
        return d


def _stage(paths, stage_dir):
    if not stage_dir:
        return {p: p for p in paths}
    os.makedirs(stage_dir, exist_ok=True)
    out = {}
    for p in paths:
        dst = os.path.join(stage_dir, os.path.basename(os.path.dirname(p)) + "__" + os.path.basename(p))
        if not os.path.exists(dst) or os.path.getsize(dst) != os.path.getsize(p):
            shutil.copyfile(p, dst + ".part")
            os.replace(dst + ".part", dst)
        out[p] = dst
    return out


class ShardIndex:
    def __init__(self, root, index_dir=None):
        self.root = root
        self.index_dir = index_dir
        self.synsets = load_synsets(root)

    def get(self, shard):
        cache = None
        if self.index_dir:
            os.makedirs(self.index_dir, exist_ok=True)
            st = os.stat(shard)
            tag = re.sub(r"[^A-Za-z0-9]+", "_", os.path.relpath(shard, self.root))
            cache = os.path.join(self.index_dir, f"{tag}_{st.st_size}_{int(st.st_mtime)}.json")
            if os.path.exists(cache):
                return [tuple(r) for r in json.load(open(cache))]
        recs = index_shard(shard, self.synsets)
        if cache:
            json.dump(recs, open(cache, "w"))
        return recs


def wds_datasets(root, transform, calib_samples, seed, train_patterns=None, val_patterns=None,
                 index_dir=None, stage_dir=None, pool_factor=4, nested=False):
    """(calibration subset of train, full val) as TarShardImages.

    nested=False (default): calib = sorted rng.choice of the pool (original selection, NOT nested across sizes: the
    pool grows with calib_samples and choice + sort reorders). nested=True: the first calib_samples images of one
    seeded permutation of the pool, in permutation order; callers fix calib_samples (the pool cap) and take prefixes."""
    idx = ShardIndex(root, index_dir)
    train_shards = find_shards(root, train_patterns or DEFAULT_TRAIN_PATTERNS)
    val_shards = find_shards(root, val_patterns or DEFAULT_VAL_PATTERNS)
    # calibration: index train shards in a seeded order until the pool is pool_factor x the request
    order = np.random.default_rng(seed).permutation(len(train_shards))
    pool, used = [], []
    for i in order:
        s = train_shards[i]
        pool += [(s,) + tuple(r) for r in idx.get(s)]
        used.append(s)
        if len(pool) >= pool_factor * calib_samples:
            break
    if nested:
        pick = np.random.default_rng(seed).permutation(len(pool))[:min(calib_samples, len(pool))]
    else:
        pick = np.sort(np.random.default_rng(seed).choice(len(pool), size=min(calib_samples, len(pool)), replace=False))
    calib = [pool[j] for j in pick]
    val = [(s,) + tuple(r) for s in val_shards for r in idx.get(s)]
    staged = _stage(sorted({r[0] for r in calib}) + val_shards, stage_dir)
    calib = [(staged[r[0]],) + r[1:] for r in calib]
    val = [(staged[r[0]],) + r[1:] for r in val]
    return TarShardImages(calib, transform), TarShardImages(val, transform), {
        "train_shards_indexed": len(used), "train_shards_total": len(train_shards), "val_shards": len(val_shards),
        "val_images": len(val), "calib_images": len(calib)}
