# experiments/train_teacher_cifar.py
"""
Trains a CIFAR teacher with a standard recipe (SGD + Nesterov momentum, cosine LR, crop/flip
augmentation) and saves it where the experiment suite expects it.

Uses the 40k training split from get_dataset, so the 10k validation split used for causal profiling
stays unseen. Example:
    python experiments/train_teacher_cifar.py --model resnet50 --dataset cifar10 --epochs 200 --seed 0
writes checkpoints/v2/resnet50_cifar10_seed0.pth and a training log <out_dir>/train_log.json
(default out_dir: next to the checkpoint, <checkpoint>.log.json).

Models: resnet18, resnet50, resnet56 (option-A), vgg16 (VGG-16-BN); datasets cifar10, cifar100.

Preemption / Slurm requeue: after every epoch the full training state (model, optimizer, scheduler,
epoch, RNG states, log) is written to <checkpoint>.resume.pt; a restarted run continues from it
(--no_resume to ignore it). On SIGUSR1/SIGTERM the run stops at the next batch boundary with exit
code 3 so the batch script can requeue it; the unfinished epoch is redone after the restart. The resume
file is deleted when training finishes.
"""
import argparse
import json
import math
import os
import random
import signal
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.DataLoader import get_dataset, get_synthetic_dataset
from src.models.registry import CIFAR_MODELS, build_model, default_checkpoint


def evaluate(model, loader, device, max_batches=None):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.size(0)
    return 100.0 * correct / total


PREEMPTED = {"flag": False}


def _on_signal(signum, frame):
    print(f"--> received signal {signum}; stopping at the next batch boundary", flush=True)
    PREEMPTED["flag"] = True


def _rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def _set_rng_state(st):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"].cpu())  # torch.load(map_location=cuda) moves RNG ByteTensors to GPU
    if st.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([t.cpu() for t in st["cuda"]])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="resnet50", choices=CIFAR_MODELS)
    parser.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", default=None, help="output path (default: checkpoints/v2/<model>_<dataset>_seed<N>.pth)")
    parser.add_argument("--out_dir", default=None, help="where train_log.json goes (default: <checkpoint>.log.json)")
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--max_batches", type=int, default=None, help="limit batches per epoch (smoke tests only)")
    parser.add_argument("--synthetic_data", action="store_true", help="random tensors instead of CIFAR (CPU smoke tests only)")
    parser.add_argument("--no_resume", action="store_true", help="ignore an existing <checkpoint>.resume.pt")
    parser.add_argument("--skip_existing", action="store_true",
                        help="exit 0 if the checkpoint and its log exist and no resume state is pending (finished run)")
    parser.add_argument("--stop_after_epochs", type=int, default=None, help="exit (code 3) after this many epochs of this run (tests)")
    args = parser.parse_args(argv)

    if args.skip_existing:
        ck = args.checkpoint or default_checkpoint(args.model, args.dataset, args.seed)
        lg = os.path.join(args.out_dir, "train_log.json") if args.out_dir else ck + ".log.json"
        if os.path.exists(ck) and os.path.exists(lg) and not os.path.exists(ck + ".resume.pt"):
            print(f"--> {ck} already trained ({lg}); skipping", flush=True)
            return
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    # Note: the train loader shuffles from the global RNG seeded above (unchanged from the v2 teacher runs).
    if args.synthetic_data:
        train_loader, _, test_loader, num_classes, _, _ = get_synthetic_dataset(args.dataset, batch_size=args.batch_size)
    else:
        train_loader, _, test_loader, num_classes, _, _ = get_dataset(args.dataset, batch_size=args.batch_size,
                                                                     data_dir=args.data_dir)
    loader_kwargs = dict(num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_loader.dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kwargs)
    test_loader = DataLoader(test_loader.dataset, batch_size=256, shuffle=False, **loader_kwargs)

    model = build_model(args.model, num_classes=num_classes).to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, nesterov=True, weight_decay=args.weight_decay)
    steps_per_epoch = args.max_batches or len(train_loader)
    # Linear warmup over the first 5% of steps, then cosine decay to zero
    total_steps = args.epochs * steps_per_epoch
    warmup = max(1, int(0.05 * total_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step + 1) / warmup if step < warmup
        else 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup))),
    )
    criterion = nn.CrossEntropyLoss()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    ckpt_path = args.checkpoint or default_checkpoint(args.model, args.dataset, args.seed)
    os.makedirs(os.path.dirname(ckpt_path) or ".", exist_ok=True)
    log_path = os.path.join(args.out_dir, "train_log.json") if args.out_dir else ckpt_path + ".log.json"
    if args.out_dir:
        os.makedirs(args.out_dir, exist_ok=True)
    train_log = {"args": vars(args), "checkpoint": ckpt_path, "epochs": []}
    resume_path = ckpt_path + ".resume.pt"
    start_epoch, t_prev = 0, 0.0
    if os.path.exists(resume_path) and not args.no_resume:
        st = torch.load(resume_path, map_location=device, weights_only=False)
        if st["args"]["model"] != args.model or st["args"]["dataset"] != args.dataset or st["args"]["seed"] != args.seed \
                or st["args"]["epochs"] != args.epochs:
            raise RuntimeError(f"{resume_path} belongs to a different run ({st['args']}); delete it or use --no_resume")
        model.load_state_dict(st["model"])
        optimizer.load_state_dict(st["optimizer"])
        scheduler.load_state_dict(st["scheduler"])
        _set_rng_state(st["rng"])
        start_epoch, train_log, t_prev = st["epoch"], st["train_log"], st.get("time_s", 0.0)
        print(f"--> resuming from {resume_path} at epoch {start_epoch}/{args.epochs}", flush=True)
    for sig in (signal.SIGUSR1, signal.SIGTERM) if hasattr(signal, "SIGUSR1") else (signal.SIGTERM,):
        signal.signal(sig, _on_signal)
    print(f"Training {args.model}/{args.dataset} seed {args.seed} for {args.epochs} epochs -> {ckpt_path} (bf16={use_bf16})", flush=True)

    t0 = time.time() - t_prev
    for epoch in range(start_epoch, args.epochs):
        model.train()
        running, seen = 0.0, 0
        for i, (x, y) in enumerate(train_loader):
            if i >= steps_per_epoch:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                loss = criterion(model(x), y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item() * y.size(0); seen += y.size(0)
            if PREEMPTED["flag"]:
                print(f"--> preempted in epoch {epoch+1}; state of epoch {epoch} is in {resume_path}", flush=True)
                sys.exit(3)
        if (epoch + 1) % 10 == 0 or epoch + 1 == args.epochs:
            acc = evaluate(model, test_loader, device, max_batches=args.max_batches)
            print(f"  epoch {epoch+1:4d}/{args.epochs} | loss {running/seen:.4f} | test acc {acc:.2f}% | {time.time()-t0:.0f}s", flush=True)
            torch.save(model.state_dict(), ckpt_path)
            train_log["epochs"].append({"epoch": epoch + 1, "loss": running / seen, "test_acc": acc, "time_s": time.time() - t0})
        tmp = resume_path + ".tmp"
        torch.save({"epoch": epoch + 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "rng": _rng_state(), "train_log": train_log,
                    "args": vars(args), "time_s": time.time() - t0}, tmp)
        os.replace(tmp, resume_path)
        if args.stop_after_epochs is not None and epoch + 1 - start_epoch >= args.stop_after_epochs and epoch + 1 < args.epochs:
            print(f"--> stopping after {args.stop_after_epochs} epoch(s) (--stop_after_epochs)", flush=True)
            sys.exit(3)

    torch.save(model.state_dict(), ckpt_path)
    final_acc = evaluate(model, test_loader, device, max_batches=args.max_batches)
    train_log.update(final_test_acc=final_acc, time_s=time.time() - t0)
    json.dump(train_log, open(log_path, "w"), indent=1)
    if os.path.exists(resume_path):
        os.remove(resume_path)
    print(f"Saved teacher to {ckpt_path} (final test acc {final_acc:.2f}%; log {log_path})", flush=True)


if __name__ == "__main__":
    main()
