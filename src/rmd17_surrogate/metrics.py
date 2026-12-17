"""Small, dependency-light metrics used by evaluate.py and the tests."""
from __future__ import annotations

import numpy as np


def mae(pred, ref) -> float:
    """Mean absolute error over all elements."""
    pred = np.asarray(pred, dtype=float)
    ref = np.asarray(ref, dtype=float)
    if pred.shape != ref.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {ref.shape}")
    return float(np.mean(np.abs(pred - ref)))
