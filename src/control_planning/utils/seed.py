"""Deterministic RNG helpers for notebooks."""

from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int = 0) -> np.random.Generator:
    """Seed Python, NumPy global RNG, and return a local Generator."""
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)
