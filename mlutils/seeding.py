"""Reproducible seeding across the usual suspects.

Seeding random and numpy is easy to remember; torch's CUDA and
cuDNN flags are not, and forgetting them is why a "seeded" run
still drifts between executions.
"""

import os
import random


def seed_everything(seed=42, deterministic=True):
    """Seed stdlib, numpy and torch if they are installed.

    Returns a dict saying which libraries were actually seeded, so a
    training script can log it instead of assuming.
    """
    seeded = {"random": True, "numpy": False, "torch": False}

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np
    except ImportError:
        pass
    else:
        np.random.seed(seed)
        seeded["numpy"] = True

    try:
        import torch
    except ImportError:
        return seeded

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    seeded["torch"] = True
    return seeded


def worker_init_fn(worker_id):
    """Pass to a DataLoader so each worker gets its own stream."""
    base = int(os.environ.get("PYTHONHASHSEED", 42))
    random.seed(base + worker_id)
