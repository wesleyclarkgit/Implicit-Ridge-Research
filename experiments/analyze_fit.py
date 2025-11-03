"""Analysis utilities comparing transformer predictions with analytical solutions.

TODO:
- Fit ridge regression to generated contexts and compare to transformer predictions.
- Evaluate correlation between learned weights and implicit ridge coefficients.
- Produce summary plots for paper Appendix A.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np

from utils.metrics import mean_squared_error
from utils.ridge import ridge_regression


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze transformer predictions against ridge regression baselines.")
    parser.add_argument("predictions", type=Path, help="Path to a .npz file containing transformer predictions.")
    parser.add_argument("--ridge-lambda", type=float, default=1e-1, help="Regularization strength for ridge regression.")
    return parser.parse_args()


def load_predictions(path: Path) -> Dict[str, np.ndarray]:
    data = np.load(path)
    return {key: data[key] for key in data.files}


def main() -> None:
    args = parse_args()
    bundle = load_predictions(args.predictions)
    xs = bundle["xs"]
    ys = bundle["ys"]
    preds = bundle["preds"]

    ridge_w = ridge_regression(xs, ys, lam=args.ridge_lambda)
    ridge_preds = xs @ ridge_w

    mse = mean_squared_error(preds, ys)
    ridge_mse = mean_squared_error(ridge_preds, ys)

    print(f"Transformer MSE: {mse:.6f}")
    print(f"Ridge MSE: {ridge_mse:.6f}")

    # TODO: Save detailed diagnostics for downstream visualization notebooks.


if __name__ == "__main__":
    main()
