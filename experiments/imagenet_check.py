"""
ImageNet-1k data sanity check: val count, label range and per-class balance, calibration subset diversity, and
the pretrained torchvision accuracy (a wrong class order shows up as ~0.1% top-1).

    python experiments/imagenet_check.py                       # tv_resnet18 + tv_resnet50 on all 50k val images
    python experiments/imagenet_check.py --models tv_resnet18 --limit 5000
    python experiments/imagenet_check.py --synthetic_data --random_teacher --limit 16   # pipeline only (CPU)

Root / format / shard patterns come from $IMAGENET_ROOT / $IMAGENET_FORMAT / $IMAGENET_TRAIN_PATTERN /
$IMAGENET_VAL_PATTERN (hpc/config.sh, hpc/imagenet_layout.env), like the suite. Writes --out (JSON, "pass")
and exits 1 on any failed check. Reference top-1 (torchvision IMAGENET1K_V1, resize 256 / crop 224):
ResNet-18 69.758%, ResNet-50 76.130%.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.registry import build_model  # noqa: E402

REF_TOP1 = {"tv_resnet18": 69.758, "tv_resnet50": 76.130}


def dataset_labels(ds):
    if hasattr(ds, "records"):                       # TarShardImages
        return np.array([r[3] for r in ds.records])
    if hasattr(ds, "targets"):                       # ImageFolder
        return np.array(ds.targets)
    if isinstance(ds, Subset):
        return dataset_labels(ds.dataset)[np.asarray(ds.indices)]
    if hasattr(ds, "tensors"):                       # synthetic TensorDataset
        return ds.tensors[1].numpy()
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=["tv_resnet18", "tv_resnet50"])
    p.add_argument("--imagenet_root", default=os.environ.get("IMAGENET_ROOT") or
                   os.path.join(os.environ.get("AIP_DATASETS", "/shared/datasets"), "imagenet-1k"))
    p.add_argument("--imagenet_format", default=os.environ.get("IMAGENET_FORMAT", "auto"))
    p.add_argument("--imagenet_train_pattern", default=os.environ.get("IMAGENET_TRAIN_PATTERN") or None)
    p.add_argument("--imagenet_val_pattern", default=os.environ.get("IMAGENET_VAL_PATTERN") or None)
    p.add_argument("--imagenet_calib", type=int, default=4096)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="evaluate only the first N val images (0 = all)")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "9")) - 1)
    p.add_argument("--tolerance", type=float, default=0.5, help="allowed |top-1 - reference| in %% on the full val")
    p.add_argument("--synthetic_data", action="store_true")
    p.add_argument("--random_teacher", action="store_true")
    p.add_argument("--out", default="results/imagenet_check.json")
    a = p.parse_args(argv)
    t0 = time.time()
    from src.utils.DataLoader import get_imagenet, get_fake_imagenet
    cache = os.environ.get("CMI_CACHE_DIR", "cache")
    if a.synthetic_data:
        _, calib_loader, val_loader, *_ = get_fake_imagenet(batch_size=8, n_val=max(16, a.limit))
    else:
        _, calib_loader, val_loader, *_ = get_imagenet(
            a.imagenet_root, calib_samples=a.imagenet_calib, seed=a.seed, batch_size=a.batch_size,
            eval_batch_size=a.batch_size, num_workers=max(0, a.num_workers), fmt=a.imagenet_format,
            train_pattern=a.imagenet_train_pattern, val_pattern=a.imagenet_val_pattern,
            index_dir=os.path.join(cache, "imagenet_index"), stage_dir=os.environ.get("IMAGENET_STAGE_DIR"))
    checks, fails = {}, []

    def check(name, ok, detail):
        checks[name] = {"ok": bool(ok), "detail": detail}
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
        if not ok:
            fails.append(name)

    vds, cds = val_loader.dataset, calib_loader.dataset
    vl, cl = dataset_labels(vds), dataset_labels(cds)
    full = not a.synthetic_data
    if full:
        check("val_count", len(vds) == 50000, f"{len(vds)} val images (expected 50000)")
        hist = np.bincount(vl, minlength=1000)
        check("val_labels", vl.min() >= 0 and vl.max() <= 999 and len(hist) == 1000 and hist.min() == 50 and hist.max() == 50,
              f"labels {vl.min()}..{vl.max()}, per class {hist.min()}..{hist.max()} (expected 0..999, 50 each)")
        n_cls = len(np.unique(cl))
        expect = min(1000, int(0.5 * len(cds)))  # a random draw of n images covers ~n(1-e^-1)... classes; loose bound
        check("calib_diversity", n_cls >= min(expect, 600) * 0.5,
              f"calibration subset: {len(cds)} images from {n_cls} classes (class-sorted shards give very few)")
    if a.limit:
        vds = Subset(vds, range(min(a.limit, len(vds))))
    loader = DataLoader(vds, batch_size=a.batch_size, shuffle=False, num_workers=max(0, a.num_workers),
                        pin_memory=torch.cuda.is_available())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    accs = {}
    for name in a.models:
        m = build_model(name, num_classes=1000, pretrained=not a.random_teacher).to(dev).eval()
        c1 = c5 = n = 0
        t = time.time()
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            for x, y in loader:
                out = m(x.to(dev, non_blocking=True)).float()
                y = y.to(dev)
                top5 = out.topk(5, 1).indices
                c1 += int((top5[:, 0] == y).sum())
                c5 += int((top5 == y[:, None]).any(1).sum())
                n += len(y)
        top1, top5 = 100.0 * c1 / n, 100.0 * c5 / n
        accs[name] = {"top1": top1, "top5": top5, "n": n, "seconds": time.time() - t}
        print(f"{name}: top-1 {top1:.3f}% top-5 {top5:.3f}% on {n} val images ({time.time() - t:.0f}s, "
              f"{n / max(1e-9, time.time() - t):.0f} img/s)", flush=True)
        if a.random_teacher or a.synthetic_data:
            continue
        ref = REF_TOP1.get(name)
        if ref is None:
            continue
        if n == 50000:
            check(f"{name}_top1", abs(top1 - ref) <= a.tolerance, f"{top1:.3f}% vs reference {ref}% (+-{a.tolerance})")
        else:
            check(f"{name}_top1_subset", top1 >= ref - 8, f"{top1:.2f}% on {n} images (reference {ref}% on 50k)")
        if top1 < 5:
            print("   top-1 near chance: the label -> class-index mapping is wrong (labels must be the position of the "
                  "wnid in the sorted list of the 1000 wnids = torchvision order)")
    res = {"pass": not fails, "fails": fails, "checks": checks, "accuracy": accs, "root": a.imagenet_root,
           "format": a.imagenet_format, "train_pattern": a.imagenet_train_pattern,
           "val_pattern": a.imagenet_val_pattern, "limit": a.limit, "synthetic": a.synthetic_data,
           "seconds": time.time() - t0}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"== {'PASS' if not fails else 'FAIL: ' + ', '.join(fails)} ({a.out}, {time.time() - t0:.0f}s)")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
