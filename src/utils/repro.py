"""Reproducibility helpers shared by the experiment scripts."""
import hashlib
import os
import random

import numpy as np
import torch


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_deterministic(seed=0):
    """Seed every RNG and request deterministic kernels (cuDNN and, where available, all torch ops).

    Must be called before the first CUDA call for CUBLAS_WORKSPACE_CONFIG to take effect.
    Ops without a deterministic implementation only warn (warn_only=True) instead of failing.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    seed_all(seed)


def file_digest(path, n_hex=12, chunk=1 << 20):
    """Short SHA-256 of a file's contents (used in cache keys so a retrained checkpoint never hits a stale cache)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()[:n_hex]
