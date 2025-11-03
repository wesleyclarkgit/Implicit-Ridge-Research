"""Basic metrics for evaluating predictions on synthetic tasks.

TODO:
- Add normalized metrics (R^2, correlation) to capture signal recovery.
- Implement per-time-step metrics for sequence-level diagnostics.
"""

from __future__ import annotations

import numpy as np


def mean_squared_error(preds: np.ndarray, targets: np.ndarray) -> float:
    """Compute mean squared error between predictions and targets."""

    residual = preds - targets
    return float(np.mean(residual**2))
