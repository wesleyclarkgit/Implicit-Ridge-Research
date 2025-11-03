"""Minimal attention-only transformer for in-context learning experiments.

The implementation keeps the architecture intentionally small so experiments remain fast and interpretable.

TODO:
- Explore tying key and query projections to study implicit regularization effects.
- Add positional encoding variants (ALiBi, rotary) to match setups from prior work.
- Implement hooks for logging internal representations during evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
from torch import nn


@dataclass
class TransformerConfig:
    """Configuration for the toy attention-only transformer."""

    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    context_length: int = 32
    token_dim: int = 2
    dropout: float = 0.1


class ResidualAttentionBlock(nn.Module):
    """Single attention block with pre-layernorm."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=config.d_model,
            num_heads=config.n_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        normed = self.ln1(x)
        attn_output, _ = self.attn(normed, normed, normed, attn_mask=attn_mask, need_weights=False)
        return x + self.dropout(attn_output)


class SmallTransformer(nn.Module):
    """Stack of residual attention blocks with learned input/output projections."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.input_proj = nn.Linear(config.token_dim, config.d_model)
        self.blocks = nn.ModuleList([ResidualAttentionBlock(config) for _ in range(config.n_layers)])
        self.ln_final = nn.LayerNorm(config.d_model)
        self.readout = nn.Linear(config.d_model, 1)

        # TODO: replace simple concatenation with more structured tokenization of (x, y) sequences.

    def forward(self, xy_tokens: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Forward pass through the transformer.

        Args:
            xy_tokens: Tensor of shape (batch, seq_len, 2) containing concatenated (x, y) pairs.
            attn_mask: Optional attention mask for autoregressive conditioning.
        """

        h = self.input_proj(xy_tokens)
        for block in self.blocks:
            h = block(h, attn_mask=attn_mask)
        h = self.ln_final(h)
        preds = self.readout(h)
        return preds.squeeze(-1)


def build_model(config: Optional[TransformerConfig] = None) -> SmallTransformer:
    """Factory function for the small transformer."""

    return SmallTransformer(config or TransformerConfig())
