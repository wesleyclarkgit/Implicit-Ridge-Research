"""Closed-form ridge regression helpers for analysis and baselines.

TODO:
- Support batched ridge fits over multiple tasks to speed up evaluation.
- Implement Bayesian posterior predictive for comparison with ridge coefficients.
"""

from __future__ import annotations

import numpy as np


def ridge_regression(xs: np.ndarray, ys: np.ndarray, lam: float = 1e-1) -> np.ndarray:
    """Compute the ridge regression solution using the normal equations."""

    d = xs.shape[1]
    identity = np.eye(d)
    gram = xs.T @ xs
    rhs = xs.T @ ys
    return np.linalg.solve(gram + lam * identity, rhs)
