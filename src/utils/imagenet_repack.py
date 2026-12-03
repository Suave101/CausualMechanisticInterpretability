"""
Repack ImageNet-1k archives into WebDataset-style tar shards that src/utils/imagenet_data.py reads
(IMAGENET_FORMAT=wds): each sample is <key>.jpg (the original JPEG bytes, not re-encoded) + <key>.cls
(the torchvision class index = position of the WordNet id in the sorted list of the 1000 wnids).

Nothing is extracted to disk: images are read straight out of the source archives and written into shards
under --out (on AI.Panther: /shared/scratch/$USER/imagenet_wds; never onto /shared/datasets).

Sources (auto-detected per archive):
  ilsvrc-train  ILSVRC2012_img_train.tar: an uncompressed tar of 1000 per-class tars n########.tar
                (read by offset, so a train subset touches only the selected images)
  flat tar      e.g. ILSVRC2012_img_val.tar (ILSVRC2012_val_00000001.JPEG ...): labels from --val_labels
  generic       any .tar / .tar.gz / .tgz whose images carry a wnid in their path (n01440764/..., HF-style
                ..._n01440764.JPEG) or a <key>.cls/.txt/.json label member. Compressed archives cannot be
                read by offset: the selected images are first copied (streamed) into an uncompressed
                staging tar under <out>/_stage/ (deleted at the end unless --keep_stage).
Val labels (--val_labels, or auto-found under --src_root): the devkit ILSVRC2012_devkit_t12.tar.gz
(data/meta.mat + data/ILSVRC2012_validation_ground_truth.txt), LOC_val_solution.csv (Kaggle), or a text file
"<image name> <wnid | torchvision index>" per line.

Train subset (--train_subset N --seed S): the N images with the smallest sha1("S:<image name>") value. The
choice depends only on the image names, so it is the same for every source format and machine. Shards are
written in a seeded random order with classes mixed, which the loader needs: it indexes train shards in a
seeded order until it has pool_factor (4) x --imagenet_calib images and draws the calibration subset from
that pool (wds_datasets). With N = 16384 = 4 x 4096 every suite seed draws its own 4096 images from the
whole repacked pool; N must be >= 4 x the largest --imagenet_calib you will use (smaller N still works,
the loader then uses the whole pool and seeds overlap more).

Resumable: the plan (which image goes into which shard) is stored in <out>/<split>/_plan.json; finished
shards are complete files (written as .part then renamed) and are skipped on restart. <split>/_COMPLETE.json
records the counts.

    python -m src.utils.imagenet_repack --src_root /shared/datasets/imagenet-1k --out /shared/scratch/$USER/imagenet_wds \\
        --train ILSVRC2012_img_train.tar --val ILSVRC2012_img_val.tar --val_labels ILSVRC2012_devkit_t12.tar.gz \\
        --train_subset 16384 --seed 0
"""
import argparse
import csv
import glob
import hashlib
import io
import json
import os
import random
import re
import sys
import tarfile
import time

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
LABEL_EXT = (".cls", ".txt", ".json")
WNID = re.compile(r"n\d{8}")
EXPECTED = {"train": 1281167, "val": 50000}
COMPRESSED = (".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def stem(name):
    """Canonical sample key: basename up to the first dot (the shard reader splits keys at the first dot), without
    the HF-style "_<wnid>" suffix, so n01440764_10026.JPEG and n01440764_10026_n01440764.JPEG are the same image."""
    return re.sub(r"_n\d{8}$", "", os.path.basename(name).split(".")[0])


def ext_of(name):
    b = os.path.basename(name)
    return "." + b.split(".", 1)[1].lower() if "." in b else ""


def is_image(name):
    return os.path.splitext(name)[1].lower() in IMG_EXT


def uval(seed, name):
    """Deterministic uniform [0, 1) value of an image name for the seeded train subset."""
    h = hashlib.sha1(f"{seed}:{stem(name)}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2.0 ** 64


def is_compressed(path):
    return path.lower().endswith(COMPRESSED)


# ---- synsets and val labels -------------------------------------------------------------------------
def read_synsets_file(path):
    """LOC_synset_mapping.txt / synsets.txt: first token of each line is a wnid. Returns sorted wnids."""
    wnids = [line.split()[0] for line in open(path) if line.strip()]
    if not all(WNID.fullmatch(w) for w in wnids):
        raise ValueError(f"{path}: not a synset list (first tokens must be wnids)")
    return sorted(set(wnids))


def parse_devkit(path):
    """ILSVRC2012_devkit_t12.tar.gz -> (sorted wnids, {val stem: wnid}). Same parsing as torchvision ImageNet."""
    from scipy.io import loadmat
    meta = gt = None
    with tarfile.open(path, "r:*") as tf:
        for m in tf:
            if m.name.endswith("data/meta.mat"):
                meta = tf.extractfile(m).read()
            elif m.name.endswith("data/ILSVRC2012_validation_ground_truth.txt"):
                gt = tf.extractfile(m).read().decode()
    if meta is None or gt is None:
        raise ValueError(f"{path}: no data/meta.mat or data/ILSVRC2012_validation_ground_truth.txt")
    syn = loadmat(io.BytesIO(meta), squeeze_me=True)["synsets"]
    id2wnid = {}
    for s in syn:
        if int(s["num_children"]) == 0:
            id2wnid[int(s["ILSVRC2012_ID"])] = str(s["WNID"])
    ids = [int(x) for x in gt.split()]
    val = {f"ILSVRC2012_val_{i + 1:08d}": id2wnid[k] for i, k in enumerate(ids)}
    return sorted(id2wnid.values()), val


def parse_val_labels(path):
    """-> ({val stem: wnid or int index}, sorted wnids or None)."""
    low = path.lower()
    if low.endswith((".tar.gz", ".tgz", ".tar")):
        wnids, val = parse_devkit(path)
        return val, wnids
    out = {}
    if low.endswith(".csv"):
        with open(path, newline="") as f:
            r = csv.reader(f)
            for row in r:
                if not row or row[0] == "ImageId":
                    continue
                w = WNID.search(row[1]) if len(row) > 1 else None
                if w:
                    out[stem(row[0])] = w.group(0)
        return out, None
    for line in open(path):
        parts = line.split()
        if len(parts) < 2:
            continue
        lab = parts[1]
        out[stem(parts[0])] = lab if WNID.fullmatch(lab) else int(lab)
    if not out:
        raise ValueError(f"{path}: no '<image> <label>' lines (a bare ILSVRC2012_validation_ground_truth.txt "
                         "needs the devkit's meta.mat: pass the devkit tar.gz)")
    return out, None


# ---- source indexing (headers only) ---------------------------------------------------------------
def _is_tar_name(name):
    return name.lower().endswith(".tar")


def index_ilsvrc_train(path, seen_wnids=None):
    """Outer tar of per-class tars -> [(image name, wnid, ('seek', path, abs offset, size))].
    seen_wnids (set) receives every class tar's wnid (also classes none of whose images are kept later)."""
    recs = []
    with open(path, "rb") as fh, tarfile.open(path, "r:") as outer:
        inner_members = [m for m in outer if m.isfile() and _is_tar_name(m.name)]
        for k, m in enumerate(inner_members):
            w = WNID.search(os.path.basename(m.name))
            if not w:
                raise ValueError(f"{path}: inner tar {m.name} is not named after a wnid")
            if seen_wnids is not None:
                seen_wnids.add(w.group(0))
            base = m.offset_data
            fh.seek(base)
            sub = io.BufferedReader(_Window(fh, base, m.size))
            with tarfile.open(fileobj=sub, mode="r:") as inner:
                for im in inner:
                    if im.isfile() and is_image(im.name):
                        recs.append((im.name, w.group(0), ("seek", path, base + im.offset_data, im.size)))
            if (k + 1) % 100 == 0:
                log(f"  indexed {k + 1}/{len(inner_members)} class tars, {len(recs)} images")
    return recs


class _Window(io.RawIOBase):
    """Read-only seekable view of [base, base + size) of an open binary file."""

    def __init__(self, fh, base, size):
        self.fh, self.base, self.size, self.pos = fh, base, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        n = max(0, min(len(b), self.size - self.pos))
        if n == 0:
            return 0
        self.fh.seek(self.base + self.pos)
        data = self.fh.read(n)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def looks_like_ilsvrc_train(path):
    if is_compressed(path):
        return False
    with tarfile.open(path, "r:") as tf:
        for i, m in enumerate(tf):
            if m.isfile():
                return _is_tar_name(m.name) and bool(WNID.search(os.path.basename(m.name)))
            if i > 10:
                break
    return False


def _label_of_member(ext, raw):
    txt = raw.decode("utf-8", "replace").strip()
    if ext == ".json":
        d = json.loads(txt)
        return int(d.get("label", d.get("cls")))
    return int(txt.split()[0])


def index_generic(path, split, keep=None, stage_dir=None):
    """Flat / WebDataset-like archive -> [(image name, label (wnid str | int | None), ref)].
    keep(name) -> bool filters images (train subset prefilter). Compressed archives are streamed once and the
    kept images copied into an uncompressed staging tar (resumable per archive via a .done marker)."""
    groups = {}
    if not is_compressed(path):
        with tarfile.open(path, "r:") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                k, e = os.path.join(os.path.dirname(m.name), stem(m.name)), ext_of(m.name)
                if is_image(m.name):
                    if keep is None or keep(m.name):
                        groups.setdefault(k, {})["img"] = (m.name, ("seek", path, m.offset_data, m.size))
                elif e in LABEL_EXT:
                    groups.setdefault(k, {})["lab"] = _label_of_member(e, tf.extractfile(m).read())
    else:
        os.makedirs(stage_dir, exist_ok=True)
        tag = re.sub(r"[^A-Za-z0-9]+", "_", os.path.basename(path))
        st_tar, st_done = os.path.join(stage_dir, tag + ".tar"), os.path.join(stage_dir, tag + ".done.json")
        if not os.path.exists(st_done):
            log(f"  streaming {path} -> {st_tar}")
            labels = {}
            with tarfile.open(path, "r:*") as src, tarfile.open(st_tar + ".part", "w", format=tarfile.GNU_FORMAT) as dst:
                for m in src:
                    if not m.isfile():
                        continue
                    k, e = os.path.join(os.path.dirname(m.name), stem(m.name)), ext_of(m.name)
                    if is_image(m.name) and (keep is None or keep(m.name)):
                        data = src.extractfile(m).read()
                        ti = tarfile.TarInfo(m.name)
                        ti.size = len(data)
                        dst.addfile(ti, io.BytesIO(data))
                    elif e in LABEL_EXT:
                        labels[k] = _label_of_member(e, src.extractfile(m).read())
            os.replace(st_tar + ".part", st_tar)
            json.dump({"labels": labels}, open(st_done, "w"))
        labels = json.load(open(st_done))["labels"]
        with tarfile.open(st_tar, "r:") as tf:
            for m in tf:
                if m.isfile() and is_image(m.name):
                    k = os.path.join(os.path.dirname(m.name), stem(m.name))
                    groups.setdefault(k, {})["img"] = (m.name, ("seek", st_tar, m.offset_data, m.size))
        for k, v in labels.items():
            if k in groups:
                groups[k]["lab"] = v
    recs = []
    for k, g in groups.items():
        if "img" not in g:
            continue
        name, ref = g["img"]
        lab = g.get("lab")
        if lab is None:
            w = WNID.search(name)
            lab = w.group(0) if w else None
        recs.append((name, lab, ref))
    return recs


# ---- plan + write ----------------------------------------------------------------------------------
def resolve_labels(recs, wnids, val_labels=None):
    """(name, wnid|int|None, ref) -> (key, int label, ref); val_labels (stem -> wnid|int) fills the gaps."""
    index = {w: i for i, w in enumerate(wnids)} if wnids else None
    out, missing = [], []
    for name, lab, ref in recs:
        if val_labels is not None and stem(name) in val_labels:
            lab = val_labels[stem(name)]
        if isinstance(lab, str):
            if index is None or lab not in index:
                raise ValueError(f"wnid {lab} of {name} not in the synset list ({len(index or {})} wnids)")
            lab = index[lab]
        if lab is None:
            missing.append(name)
            continue
        out.append((re.sub(r"[^A-Za-z0-9_-]", "_", stem(name)), int(lab), ref))
    if missing:
        raise ValueError(f"{len(missing)} images without a label (e.g. {missing[:3]}); pass --val_labels "
                         "(devkit tar.gz / LOC_val_solution.csv / '<image> <label>' txt) or --synsets")
    keys = [r[0] for r in out]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate image keys across the source archives")
    return out


def write_shards(records, out_dir, prefix, shard_size, seed, meta):
    """Seeded shuffle -> shards of shard_size; plan in _plan.json; resumable; returns counts."""
    os.makedirs(out_dir, exist_ok=True)
    plan_path = os.path.join(out_dir, "_plan.json")
    if os.path.exists(plan_path):
        plan = json.load(open(plan_path))
        if plan["meta"] != meta:
            raise RuntimeError(f"{plan_path} was made with different arguments ({plan['meta']} vs {meta}); "
                               f"delete {out_dir} to start over")
        log(f"  resuming plan {plan_path}")
    else:
        recs = sorted(records, key=lambda r: r[0])
        random.Random(seed).shuffle(recs)
        shards = [recs[i:i + shard_size] for i in range(0, len(recs), shard_size)]
        plan = {"meta": meta, "shards": [[[k, l, list(ref)] for k, l, ref in s] for s in shards]}
        json.dump(plan, open(plan_path + ".part", "w"))
        os.replace(plan_path + ".part", plan_path)
    fhs = {}
    written = skipped = 0
    try:
        for i, shard in enumerate(plan["shards"]):
            dst = os.path.join(out_dir, f"{prefix}-{i:06d}.tar")
            if os.path.exists(dst):
                skipped += 1
                continue
            # read in file-offset order (sequential I/O on the source), write in plan order
            order = sorted(range(len(shard)), key=lambda j: (shard[j][2][1], shard[j][2][2]))
            data = [None] * len(shard)
            for j in order:
                _, path, off, size = shard[j][2]
                fh = fhs.get(path) or fhs.setdefault(path, open(path, "rb"))
                fh.seek(off)
                data[j] = fh.read(size)
                if len(data[j]) != size:
                    raise IOError(f"short read {path}@{off}")
            with tarfile.open(dst + ".part", "w", format=tarfile.GNU_FORMAT) as tf:
                for (key, label, _), img in zip(shard, data):
                    for name, payload in ((key + ".jpg", img), (key + ".cls", str(label).encode())):
                        ti = tarfile.TarInfo(name)
                        ti.size = len(payload)
                        ti.mtime = 0
                        tf.addfile(ti, io.BytesIO(payload))
            os.replace(dst + ".part", dst)
            written += 1
            if written % 50 == 0:
                log(f"  {prefix}: {written + skipped}/{len(plan['shards'])} shards")
    finally:
        for fh in fhs.values():
            fh.close()
    labels = [r[1] for s in plan["shards"] for r in s]
    hist = {}
    for l in labels:
        hist[l] = hist.get(l, 0) + 1
    counts = {"images": len(labels), "shards": len(plan["shards"]), "written_now": written,
              "skipped_existing": skipped, "classes": len(hist),
              "per_class_min": min(hist.values()) if hist else 0, "per_class_max": max(hist.values()) if hist else 0}
    json.dump(dict(meta=meta, **counts), open(os.path.join(out_dir, "_COMPLETE.json"), "w"), indent=1)
    return counts


def find_sources(src_root, spec):
    """Comma-separated paths or globs (relative to src_root unless absolute)."""
    out = []
    for s in [x for x in (spec or "").split(",") if x]:
        p = s if os.path.isabs(s) else os.path.join(src_root, s)
        hits = sorted(glob.glob(p))
        if not hits:
            raise FileNotFoundError(f"no source archive matches {p}")
        out += hits
    return out


def find_val_labels(src_root):
    pats = ["*devkit*t12*.tar.gz", "*devkit*.tar.gz", "LOC_val_solution.csv", "*val*label*.txt", "val.txt",
            "*/*devkit*.tar.gz", "*/LOC_val_solution.csv", "*/*val*label*.txt"]
    for p in pats:
        hits = sorted(glob.glob(os.path.join(src_root, p)))
        if hits:
            return hits[0]
    return None


def find_synsets(src_root):
    for p in ("LOC_synset_mapping.txt", "synsets.txt", "imagenet_synsets.txt", "*/LOC_synset_mapping.txt"):
        hits = sorted(glob.glob(os.path.join(src_root, p)))
        if hits:
            return hits[0]
    return None


def _rel(src_root, path):
    """A path given relative to --src_root (as the probe prints them), else as given."""
    if path and not os.path.isabs(path) and not os.path.exists(path):
        return os.path.join(src_root, path)
    return path


def repack(args):
    t0 = time.time()
    args.val_labels, args.synsets = _rel(args.src_root, args.val_labels), _rel(args.src_root, args.synsets)
    synset_file = args.synsets or find_synsets(args.src_root)
    wnids = read_synsets_file(synset_file) if synset_file else None
    val_labels = None
    splits = ["train", "val"] if args.split == "both" else [args.split]
    if "val" in splits:
        lab_file = args.val_labels or find_val_labels(args.src_root)
        if lab_file:
            val_labels, dk_wnids = parse_val_labels(lab_file)
            log(f"val labels: {lab_file} ({len(val_labels)} entries)")
            if dk_wnids and not wnids:
                wnids = dk_wnids
    if wnids is None and "val" not in splits:
        dk = find_val_labels(args.src_root)
        if dk and dk.lower().endswith((".tar.gz", ".tgz")):
            wnids = parse_devkit(dk)[0]
            log(f"synsets: {len(wnids)} leaf wnids from {dk}")
    summary = {}
    train_recs = None
    if "train" in splits or (wnids is None and args.train):
        srcs = find_sources(args.src_root, args.train)
        if not srcs:
            raise ValueError("--train is required (path/glob of the train archive(s))")
        n = args.train_subset
        # compressed sources are streamed once and only a prefiltered superset (generous threshold) is staged;
        # seekable sources index every image. Either way the subset is the N smallest uval() values.
        if n:
            thr = min(1.0, 1.25 * n / args.expected_train + 1e-3)
            keep = lambda name: uval(args.seed, name) < thr
        else:
            keep = None
        train_recs, seen, complete = [], set(), True
        for s in srcs:
            log(f"indexing train source {s}")
            if looks_like_ilsvrc_train(s):
                recs = index_ilsvrc_train(s, seen)  # every class tar is listed: the wnid list is complete
            else:
                recs = index_generic(s, "train", keep=keep if is_compressed(s) else None,
                                     stage_dir=os.path.join(args.out, "_stage"))
                complete = complete and not (n and is_compressed(s))
            train_recs += recs
            seen |= {r[1] for r in recs if isinstance(r[1], str)}
        if wnids is None:
            if not complete:
                raise ValueError(f"a train subset saw {len(seen)} wnids, cannot infer the 1000 classes; pass "
                                 "--synsets or the devkit (--val_labels ...devkit_t12.tar.gz)")
            wnids = sorted(seen)
            log(f"synsets: {len(wnids)} wnids from the train archive(s)")
        if n:
            train_recs.sort(key=lambda r: uval(args.seed, r[0]))
            if len(train_recs) < n:
                log(f"WARNING: prefilter kept {len(train_recs)} < {n} images (fewer train images than expected?)")
            train_recs = train_recs[:n]
    if wnids is not None and len(wnids) != 1000:
        log(f"WARNING: {len(wnids)} wnids (expected 1000)")
    if "train" in splits:
        recs = resolve_labels(train_recs, wnids)
        meta = {"split": "train", "subset": args.train_subset, "seed": args.seed, "shard_size": args.shard_size,
                "sources": find_sources(args.src_root, args.train)}
        c = write_shards(recs, os.path.join(args.out, "train"), "train", args.shard_size, args.seed, meta)
        summary["train"] = c
        log(f"train: {c}")
        exp = args.train_subset or EXPECTED["train"]
        if c["images"] != exp:
            log(f"WARNING: train has {c['images']} images, expected {exp}")
    if "val" in splits:
        srcs = find_sources(args.src_root, args.val)
        if not srcs:
            raise ValueError("--val is required (path/glob of the val archive(s))")
        recs = []
        for s in srcs:
            log(f"indexing val source {s}")
            recs += index_generic(s, "val", stage_dir=os.path.join(args.out, "_stage"))
        recs = resolve_labels(recs, wnids, val_labels)
        meta = {"split": "val", "shard_size": args.shard_size, "sources": srcs}
        c = write_shards(recs, os.path.join(args.out, "val"), "val", args.shard_size, 0, meta)
        summary["val"] = c
        log(f"val: {c}")
        if c["images"] != EXPECTED["val"] or c["classes"] != 1000 or c["per_class_min"] != 50:
            log(f"WARNING: val has {c['images']} images / {c['classes']} classes / {c['per_class_min']}-"
                f"{c['per_class_max']} per class (expected 50000 / 1000 / 50)")
    if wnids:
        with open(os.path.join(args.out, "synsets.txt"), "w") as f:
            f.write("".join(w + "\n" for w in wnids))
    stage = os.path.join(args.out, "_stage")
    if os.path.isdir(stage) and not args.keep_stage and all(
            os.path.exists(os.path.join(args.out, s, "_COMPLETE.json")) for s in splits):
        import shutil
        shutil.rmtree(stage)
    log(f"done in {time.time() - t0:.0f}s: {json.dumps(summary)}")
    return summary


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src_root", default=os.environ.get("IMAGENET_SRC_ROOT") or os.environ.get("IMAGENET_ROOT", "."))
    p.add_argument("--out", required=True)
    p.add_argument("--train", default=None, help="train archive(s): paths/globs relative to --src_root, comma-separated")
    p.add_argument("--val", default=None, help="val archive(s)")
    p.add_argument("--val_labels", default=None, help="devkit tar.gz | LOC_val_solution.csv | '<image> <label>' txt")
    p.add_argument("--synsets", default=None, help="wnid list (LOC_synset_mapping.txt); default: found in --src_root, "
                   "else from the devkit or the train class tars")
    p.add_argument("--split", default="both", choices=["train", "val", "both"])
    p.add_argument("--train_subset", type=int, default=0, help="0 = all 1,281,167 train images")
    p.add_argument("--seed", type=int, default=0, help="subset + shard-order seed")
    p.add_argument("--shard_size", type=int, default=1000)
    p.add_argument("--expected_train", type=int, default=EXPECTED["train"],
                   help="train images in the source (only sets the prefilter threshold for compressed archives)")
    p.add_argument("--keep_stage", action="store_true")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        repack(args)
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
