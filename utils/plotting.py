"""Plotting utilities for visualizing transformer fits and baselines.

TODO:
- Implement comparison plots between transformer predictions and ridge/Bayes fits.
- Add attention heatmaps to inspect learned context usage.
- Provide notebook-friendly wrappers for consistent styling.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def plot_predictions(xs: np.ndarray, ys: np.ndarray, preds: np.ndarray) -> plt.Figure:
    """Create a simple scatter plot comparing predictions with ground truth."""

    fig, ax = plt.subplots()
    ax.scatter(range(len(ys)), ys, label="Ground truth", alpha=0.7)
    ax.scatter(range(len(preds)), preds, label="Predictions", alpha=0.7)
    ax.set_xlabel("Context index")
    ax.set_ylabel("Target value")
    ax.legend()
    ax.set_title("Transformer vs. ground truth")
    return fig
