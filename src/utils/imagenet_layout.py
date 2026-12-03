"""
Read-only ImageNet-1k layout probe (standard library only: safe on the login node, no torch import).

    python -m src.utils.imagenet_layout [--root DIR] [--write hpc/imagenet_layout.env] [--count_val]

Classifies the dataset directory and prints the hpc/config.sh values, or the exact repack command:

  kind        meaning                                                       action
  folder      train/<wnid>/*.JPEG and val/<wnid>/*.JPEG                     IMAGENET_FORMAT=folder
  wds         uncompressed tar shards, labels as <key>.cls/.txt/.json       IMAGENET_FORMAT=wds + patterns
              members or a wnid in the member path + a synset file
  ilsvrc      original ILSVRC2012_img_train.tar (per-class tars) +          repack (hpc/imagenet_repack.sbatch)
              ILSVRC2012_img_val.tar (flat) + devkit/label file
  compressed  .tar.gz / .tgz archives (e.g. HF train_images_*.tar.gz)       repack (not readable by offset)
  wds_sorted  wds shards that each hold only a few classes                  repack --train_subset (the loader's
                                                                            seeded calibration pool would cover
                                                                            only ~a dozen classes)
  wds_nolabel uncompressed shards with wnid paths but no synset file        repack
  parquet     HF parquet files                                              unsupported (no pyarrow in .venv)
  unknown / noaccess / missing

Exit codes: 0 usable as is, 3 needs the repack, 4 unsupported/unknown, 2 no access / missing.
"""
import argparse
import glob
import json
import os
import re
import sys
import tarfile

IMG_EXT = (".jpg", ".jpeg", ".png", ".webp")
LABEL_EXT = (".cls", ".txt", ".json")
WNID = re.compile(r"n\d{8}")
ARCHIVE_EXT = (".tar", ".tar.gz", ".tgz", ".parquet", ".zip", ".tar.bz2", ".tar.xz")
SYNSET_FILES = ("LOC_synset_mapping.txt", "synsets.txt", "imagenet_synsets.txt")  # imagenet_data.load_synsets


def _ext(name):
    low = name.lower()
    for e in (".tar.gz", ".tar.bz2", ".tar.xz"):
        if low.endswith(e):
            return e
    return os.path.splitext(low)[1]


def tree(root, max_depth=3, max_lines=120):
    """Lines 'path  files=N dirs=M size=...' for every directory up to max_depth (entries counted, not listed)."""
    lines = []

    def walk(d, depth):
        if len(lines) >= max_lines:
            return
        try:
            ents = list(os.scandir(d))
        except OSError as e:
            lines.append(f"{os.path.relpath(d, root)}/  <{e.strerror}>")
            return
        files = [e for e in ents if e.is_file(follow_symlinks=True)]
        dirs = sorted((e for e in ents if e.is_dir(follow_symlinks=True)), key=lambda e: e.name)
        size = 0
        for e in files[:2000]:
            try:
                size += e.stat().st_size
            except OSError:
                pass
        approx = "~" if len(files) > 2000 else ""
        exts = {}
        for e in files:
            exts[_ext(e.name) or "(none)"] = exts.get(_ext(e.name) or "(none)", 0) + 1
        top = ", ".join(f"{k}:{v}" for k, v in sorted(exts.items(), key=lambda kv: -kv[1])[:5])
        lines.append(f"{'  ' * depth}{os.path.relpath(d, root)}/  files={len(files)} dirs={len(dirs)} "
                     f"size{approx}={size / 1e9:.2f}GB {('[' + top + ']') if top else ''}")
        if depth < max_depth:
            if len(dirs) > 20:
                lines.append(f"{'  ' * (depth + 1)}... {len(dirs)} subdirectories, e.g. "
                             + " ".join(e.name for e in dirs[:5]))
                walk(dirs[0].path, depth + 1)
            else:
                for e in dirs:
                    walk(e.path, depth + 1)
    walk(root, 0)
    return lines


def find_files(root, max_depth=4):
    """All archive / label-ish files up to max_depth (relative paths), without descending into class dirs."""
    out = []
    for d, dirs, files in os.walk(root):
        depth = os.path.relpath(d, root).count(os.sep) + (0 if d == root else 1)
        if depth >= max_depth or len(dirs) > 200:
            dirs[:] = []
        for f in files:
            out.append(os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/"))
    return sorted(out)


def split_of(rel):
    low = rel.lower()
    base = os.path.basename(low)
    if "test" in base and "val" not in base and "train" not in base:
        return "test"
    for key, split in (("train", "train"), ("validation", "val"), ("val", "val")):
        if key in base:
            return split
    parts = low.split("/")[:-1]
    for p in reversed(parts):
        if "train" in p:
            return "train"
        if "val" in p:
            return "val"
        if "test" in p:
            return "test"
    return None


def pattern_for(root, files):
    """Glob (relative to root) that matches exactly `files` (same directory), or None."""
    dirs = {os.path.dirname(f) for f in files}
    if len(dirs) != 1:
        return None
    d = dirs.pop()
    ext = _ext(files[0])
    cands = [f"{d}/*{ext}" if d else "*" + ext]
    names = [os.path.basename(f) for f in files]
    pre = os.path.commonprefix(names)
    stem = re.match(r"[A-Za-z]+[-_.]?", names[0])  # e.g. "train-" / "val-" (also right for a single shard)
    for q in ([pre[:-len(ext)] if pre.endswith(ext) else pre] if pre else []) + ([stem.group(0)] if stem else []):
        if q:
            cands.append(f"{d}/{q}*{ext}" if d else f"{q}*{ext}")
    for c in cands:
        hits = sorted(os.path.relpath(h, root).replace(os.sep, "/") for h in glob.glob(os.path.join(root, c)))
        if hits == sorted(files):
            return c
    return None


def inspect_tar(path, n=20, scan=400):
    """First n member names, label/wnid evidence and label diversity over the first `scan` samples."""
    info = {"members": [], "nested_tars": False, "label_members": 0, "wnid_paths": 0, "images": 0,
            "labels_seen": [], "error": None}
    try:
        with tarfile.open(path, "r:*") as tf:
            labels = []
            for i, m in enumerate(tf):
                if len(info["members"]) < n:
                    info["members"].append(f"{m.name} ({m.size} B)")
                if not m.isfile():
                    continue
                e = _ext(m.name)
                if e == ".tar":
                    if not info["nested_tars"]:  # original ILSVRC train tar: peek into the first class tar
                        try:
                            with tarfile.open(fileobj=tf.extractfile(m), mode="r:") as inner:
                                for k, im in enumerate(inner):
                                    if k >= 5:
                                        break
                                    info["members"].append(f"   {m.name} -> {im.name} ({im.size} B)")
                        except (tarfile.TarError, OSError) as ex:
                            info["members"].append(f"   {m.name}: cannot open as tar ({ex})")
                    info["nested_tars"] = True
                elif e in IMG_EXT:
                    info["images"] += 1
                    w = WNID.search(m.name)
                    if w:
                        info["wnid_paths"] += 1
                        labels.append(w.group(0))
                elif e in LABEL_EXT:
                    info["label_members"] += 1
                    try:
                        raw = tf.extractfile(m).read(200).decode("utf-8", "replace").strip()
                        if e == ".json":
                            d = json.loads(raw)
                            labels.append(str(d.get("label", d.get("cls"))))
                        else:
                            labels.append(raw.split()[0])
                    except Exception:  # noqa: BLE001 - evidence only
                        pass
                if i >= scan:
                    break
            info["labels_seen"] = labels
    except (tarfile.TarError, OSError, EOFError) as e:
        info["error"] = f"{type(e).__name__}: {e}"
    return info


SHARD_SUBDIRS = ("shards", "wds", "webdataset")


def probe(root, inspect=True):
    r = {"root": root, "kind": "unknown", "format": None, "train_pattern": None, "val_pattern": None,
         "notes": [], "train": [], "val": [], "label_files": [], "synset_files": [], "inspect": {}}
    if not os.path.exists(root):
        r["kind"] = "missing"
        return r
    if not os.access(root, os.R_OK | os.X_OK):
        r["kind"] = "noaccess"
        return r
    # folder layout
    tv, vv = os.path.join(root, "train"), os.path.join(root, "val")
    if os.path.isdir(tv) and os.path.isdir(vv):
        vsub = [d for d in glob.glob(os.path.join(vv, "n*")) if os.path.isdir(d)]
        tsub = [d for d in glob.glob(os.path.join(tv, "n*")) if os.path.isdir(d)]
        if len(vsub) == 1000 and len(tsub) == 1000:
            r.update(kind="folder", format="folder")
            return r
        if tsub and not vsub and glob.glob(os.path.join(vv, "*.JPEG"))[:1]:
            r["notes"].append("train/ has class folders but val/ is flat: ImageFolder needs val/<wnid>/ "
                              "(not supported; would require extraction/relabelling)")
    # A ready-made WebDataset shard directory next to the original archives (e.g. AI.Panther's
    # imagenet-1k/{archives,shards}) wins over repacking: probe it on its own and use it if readable.
    for sub in SHARD_SUBDIRS:
        sd = os.path.join(root, sub)
        if (os.path.isdir(sd) and glob.glob(os.path.join(sd, "train*.tar"))
                and glob.glob(os.path.join(sd, "val*.tar"))):
            rs = probe(sd, inspect=inspect)
            if rs["kind"] in ("wds", "folder"):
                rs["notes"].append(f"using the ready-made shards in {sub}/ (ignoring the original archives "
                                   f"elsewhere under {root})")
                return rs
            r["notes"].append(f"{sub}/ holds train/val tars but probes as '{rs['kind']}': "
                              + "; ".join(rs["notes"]))
    files = find_files(root)
    archives = [f for f in files if _ext(f) in ARCHIVE_EXT]
    r["label_files"] = [f for f in files if re.search(r"devkit|LOC_val_solution|ground_truth|val.*label|^val\.txt$",
                                                       os.path.basename(f), re.I)]
    r["synset_files"] = [f for f in files if os.path.basename(f) in SYNSET_FILES]
    by = {"train": [], "val": []}
    for f in archives:
        s = split_of(f)
        if s in by:
            by[s].append(f)
    r["train"], r["val"] = by["train"], by["val"]
    if not archives:
        r["notes"].append("no archives (.tar/.tar.gz/.parquet/...) found up to depth 4")
        return r
    if any(_ext(f) == ".parquet" for f in archives):
        r["kind"] = "parquet"
        r["notes"].append("parquet shards (HF datasets format): the reader and the repacker need tar archives; "
                          "pyarrow is not in the .venv. Ask for / point at the tar version, or convert manually.")
        return r
    if not by["train"] or not by["val"]:
        r["notes"].append(f"could not tell train from val archives by name: {archives[:10]}")
        return r
    if inspect:
        r["inspect"]["train"] = (by["train"][0], inspect_tar(os.path.join(root, by["train"][0])))
        r["inspect"]["val"] = (by["val"][0], inspect_tar(os.path.join(root, by["val"][0])))
    ti = r["inspect"].get("train", (None, {}))[1]
    vi = r["inspect"].get("val", (None, {}))[1]
    compressed = [f for f in by["train"] + by["val"] if _ext(f) in (".tar.gz", ".tgz", ".tar.bz2", ".tar.xz", ".zip")]
    if ti.get("nested_tars") or (len(by["train"]) == 1 and os.path.basename(by["train"][0]).startswith("ILSVRC2012_img_train")):
        r["kind"] = "ilsvrc"
        if not vi.get("label_members") and not vi.get("wnid_paths") and not r["label_files"]:
            r["notes"].append("the val archive has no labels and no devkit/LOC_val_solution.csv/label file was "
                              "found: download ILSVRC2012_devkit_t12.tar.gz (image-net.org) to scratch and pass "
                              "--val_labels")
        return r
    if compressed:
        r["kind"] = "compressed"
        if not vi.get("label_members") and not vi.get("wnid_paths") and not r["label_files"]:
            r["notes"].append("no val labels found (no label members/wnid names/label file)")
        return r
    if ti.get("error") or vi.get("error"):
        r["notes"].append(f"tar read error: {ti.get('error') or vi.get('error')}")
        return r
    tp, vp = pattern_for(root, by["train"]), pattern_for(root, by["val"])
    r["train_pattern"], r["val_pattern"] = tp, vp
    has_lab = lambda i: i.get("label_members", 0) > 0
    has_wnid = lambda i: i.get("wnid_paths", 0) > 0 and i.get("wnid_paths") == i.get("images")
    root_synsets = [f for f in r["synset_files"] if os.path.dirname(f) == ""]
    ok = True
    for name, i in (("train", ti), ("val", vi)):
        if has_lab(i):
            continue
        if has_wnid(i) and root_synsets:
            continue
        ok = False
        r["notes"].append(f"{name} shards: " + ("wnid paths but no synset file directly under the root "
                          f"({'/'.join(SYNSET_FILES)})" if has_wnid(i) else "no label members and no wnid paths"))
    if not ok:
        r["kind"] = "wds_nolabel"
        return r
    if tp is None or vp is None:
        r["kind"] = "unknown"
        r["notes"].append("train/val shards are spread over several directories; set the patterns by hand "
                          f"(train e.g. {by['train'][:2]}, val e.g. {by['val'][:2]})")
        return r
    labs = ti.get("labels_seen", [])
    if len(labs) >= 100 and len(set(labs)) < 20:
        r["kind"] = "wds_sorted"
        r["notes"].append(f"the first train shard's first {len(labs)} samples cover only {len(set(labs))} classes: "
                          "class-sorted shards would give a calibration subset of ~a dozen classes")
        return r
    r.update(kind="wds", format="wds")
    return r


def count_val(root, pattern):
    n = 0
    for p in sorted(glob.glob(os.path.join(root, pattern))):
        with tarfile.open(p, "r:") as tf:
            n += sum(1 for m in tf if m.isfile() and _ext(m.name) in IMG_EXT)
    return n


RC = {"folder": 0, "wds": 0, "ilsvrc": 3, "compressed": 3, "wds_sorted": 3, "wds_nolabel": 3, "parquet": 4,
      "unknown": 4, "noaccess": 2, "missing": 2}


def repack_hint(r, project_out="/shared/scratch/$USER/imagenet_wds"):
    t = ",".join(r["train"]) if r["train"] else "<train archive>"
    v = ",".join(r["val"]) if r["val"] else "<val archive>"
    lab = f" --val_labels {r['label_files'][0]}" if r["label_files"] else ""
    return (f"sbatch hpc/imagenet_repack.sbatch --train {t} --val {v}{lab} --train_subset 16384 --seed 0\n"
            f"    (writes {project_out}/{{train,val}} and, when the counts are right, hpc/imagenet_layout.env)")


def write_env(path, root, fmt, tp, vp):
    with open(path, "w") as f:
        f.write("# written by hpc/imagenet_probe.sh / hpc/imagenet_repack.sbatch; sourced by hpc/config.sh.\n"
                "# Explicitly exported variables still win (':=' only fills unset ones). Delete to reconfigure.\n")
        f.write(f': "${{IMAGENET_ROOT:={root}}}"\n: "${{IMAGENET_FORMAT:={fmt}}}"\n')
        f.write(f': "${{IMAGENET_TRAIN_PATTERN:={tp or ""}}}"\n: "${{IMAGENET_VAL_PATTERN:={vp or ""}}}"\n')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.environ.get("IMAGENET_ROOT") or
                   os.path.join(os.environ.get("AIP_DATASETS", "/shared/datasets"), "imagenet-1k"))
    p.add_argument("--write", default=None, help="write the env file (hpc/imagenet_layout.env) when usable")
    p.add_argument("--count_val", action="store_true", help="count val images (reads every val tar header)")
    p.add_argument("--no_tree", action="store_true")
    a = p.parse_args(argv)
    root = a.root
    print(f"== ImageNet root: {root}")
    if not a.no_tree and os.access(root, os.R_OK | os.X_OK):
        print("== tree (depth 3; counts per directory)")
        print("\n".join(tree(root)))
    r = probe(root)
    if r["root"] != root:
        print(f"== using shard root {r['root']}")
        root = r["root"]
    for split in ("train", "val"):
        if split in r["inspect"]:
            path, i = r["inspect"][split]
            print(f"== first {split} archive: {path}")
            if i.get("error"):
                print(f"   error: {i['error']}")
            for m in i["members"]:
                print(f"   {m}")
            print(f"   images={i['images']} label_members={i['label_members']} wnid_paths={i['wnid_paths']} "
                  f"nested_tars={i['nested_tars']} distinct_labels_in_first_samples={len(set(i['labels_seen']))}")
    print(f"== archives: train={len(r['train'])} (e.g. {r['train'][:3]}) val={len(r['val'])} (e.g. {r['val'][:3]})")
    print(f"== label files: {r['label_files'] or 'none'}; synset files: {r['synset_files'] or 'none'}")
    for n in r["notes"]:
        print(f"!! {n}")
    kind = r["kind"]
    print(f"== layout: {kind}")
    rc = RC[kind]
    if kind in ("folder", "wds"):
        if a.count_val and kind == "wds":
            n = count_val(root, r["val_pattern"])
            print(f"== val images: {n} (expected 50000)")
            if n != 50000:
                print("!! val count is not 50000; check IMAGENET_VAL_PATTERN")
                rc = 4
        print("== put in hpc/config.sh (or hpc/imagenet_layout.env):")
        print(f"   IMAGENET_ROOT={root}\n   IMAGENET_FORMAT={r['format']}")
        if kind == "wds":
            print(f"   IMAGENET_TRAIN_PATTERN={r['train_pattern']}\n   IMAGENET_VAL_PATTERN={r['val_pattern']}")
        if a.write and rc == 0:
            write_env(a.write, root, r["format"], r["train_pattern"], r["val_pattern"])
            print(f"== wrote {a.write}")
    elif rc == 3:
        print("== not directly readable by the suite. Fallback: repack into WebDataset shards on scratch "
              "(CPU job, nothing extracted):")
        print("   " + repack_hint(r))
    elif kind == "noaccess":
        print("!! permission denied: access to imagenet-1k is not granted yet for this account "
              "(group ad-idm-ai-panther-datasets-imagenet; see hpc/README.md)")
    elif kind == "missing":
        print("!! root does not exist (module load datasets/imagenet-1k? $IMAGENET_ROOT?)")
    else:
        print("!! unsupported layout: send this output to the maintainer. Options: (a) if the shards are tar "
              "files with labels, set IMAGENET_FORMAT=wds and the two patterns by hand in hpc/config.sh; "
              "(b) if they are tars of images with a label file, use hpc/imagenet_repack.sbatch with explicit "
              "--train/--val/--val_labels; (c) parquet: needs a converter (not provided)")
    print(f"== probe exit code {rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
