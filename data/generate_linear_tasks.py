"""Utility to generate synthetic linear regression tasks for ICL experiments.

This script creates sequences of (x, y) pairs drawn from a linear model with Gaussian noise.
The generated data can be used to train transformers for in-context learning.

TODO:
- Support batched task generation for different prior distributions over weights.
- Integrate with experiment tracking to log dataset parameters.
- Add hooks to save datasets in formats consumed directly by training scripts.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np


@dataclass
class LinearTaskConfig:
    """Configuration for a single synthetic linear regression task."""

    dim: int
    seq_len: int
    noise_std: float
    weight_scale: float


def generate_linear_task(config: LinearTaskConfig) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate feature vectors, labels, and ground-truth weights.

    Returns a tuple of (xs, ys, w) where xs has shape (seq_len, dim), ys has shape (seq_len,),
    and w has shape (dim,).
    """

    rng = np.random.default_rng()
    w = rng.normal(scale=config.weight_scale, size=(config.dim,))
    xs = rng.normal(size=(config.seq_len, config.dim))
    noise = rng.normal(scale=config.noise_std, size=(config.seq_len,))
    ys = xs @ w + noise
    return xs, ys, w


def save_task(xs: np.ndarray, ys: np.ndarray, w: np.ndarray, output_path: Path) -> None:
    """Persist the generated task to a .npz file."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, xs=xs, ys=ys, w=w)


def parse_args() -> Tuple[LinearTaskConfig, Path]:
    parser = argparse.ArgumentParser(description="Generate a synthetic linear regression task.")
    parser.add_argument("--dim", type=int, default=8, help="Number of input features.")
    parser.add_argument("--seq-len", type=int, default=32, help="Number of context points in the task.")
    parser.add_argument("--noise-std", type=float, default=0.1, help="Standard deviation of observation noise.")
    parser.add_argument(
        "--weight-scale", type=float, default=1.0, help="Standard deviation used to sample ground-truth weights."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/synthetic_task.npz"),
        help="Path where the generated task is stored.",
    )
    args = parser.parse_args()
    return LinearTaskConfig(dim=args.dim, seq_len=args.seq_len, noise_std=args.noise_std, weight_scale=args.weight_scale), args.out


def main() -> None:
    config, output_path = parse_args()
    xs, ys, w = generate_linear_task(config)
    save_task(xs, ys, w, output_path)
    print(f"Saved task to {output_path}")


if __name__ == "__main__":
    main()
