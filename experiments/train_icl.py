"""Training script for in-context learning experiments with small transformers.

This module wires together synthetic data, the transformer model, and training utilities.

TODO:
- Implement curriculum over sequence lengths inspired by Bai et al. (2023).
- Add evaluation hooks comparing predictions to analytical ridge regression solutions.
- Integrate experiment tracking (Weights & Biases or equivalent) for reproducibility.
"""

from __future__ import annotations

import argparse
import numpy as np
import torch
from torch import nn, optim

from data.generate_linear_tasks import LinearTaskConfig, generate_linear_task
from models.small_transformer import TransformerConfig, build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small transformer on synthetic linear tasks.")
    parser.add_argument("--steps", type=int, default=10, help="Number of gradient steps for the stub training loop.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Learning rate for Adam optimizer.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device to use.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    config = LinearTaskConfig(dim=4, seq_len=16, noise_std=0.1, weight_scale=1.0)
    xs, ys, w = generate_linear_task(config)

    # Simple tokenization: concatenate x and y for context tokens.
    tokens = torch.from_numpy(np.concatenate([xs, ys[:, None]], axis=1)).float().unsqueeze(0)

    model = build_model(TransformerConfig(token_dim=tokens.shape[-1]))
    model.to(device)
    tokens = tokens.to(device)
    ys_tensor = torch.from_numpy(ys).float().unsqueeze(0).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

    for step in range(args.steps):
        optimizer.zero_grad()
        preds = model(tokens)
        loss = criterion(preds, ys_tensor)
        loss.backward()
        optimizer.step()
        print(f"step={step} loss={loss.item():.4f}")

    # TODO: log comparisons against ridge regression baseline and Bayesian posterior predictive.


if __name__ == "__main__":
    main()
