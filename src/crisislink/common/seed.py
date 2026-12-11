"""Seeding for reproducible runs (Python, NumPy and PyTorch when installed)."""

from __future__ import annotations

import os
import random


def set_seed(seed: int, deterministic_torch: bool = False) -> None:
    """Seed every random number generator CrisisLink uses.

    Args:
        seed: the seed, normally ``cfg.app.seed``.
        deterministic_torch: also force deterministic PyTorch kernels (slower; use for
            final paper runs).

    Note: ``PYTHONHASHSEED`` set here only affects child processes; for a fully
    deterministic ``hash()`` set it in the shell before starting Python.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
