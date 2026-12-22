"""Rotary position embedding, interleaved convention.

Dims 2j and 2j + 1 of each head rotate together by angle pos * base^(-2j / head_dim),
j = 0 .. head_dim/2 - 1. Positions count from 0, so BOS is position 0. cos and sin are
cached for `max_T` positions (512 covers the 257-token S3 long evaluation).
"""

from __future__ import annotations

import torch
from torch import nn


class RoPE(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0, max_T: int = 512):
        super().__init__()
        if head_dim % 2:
            raise ValueError("head_dim must be even")
        j = torch.arange(head_dim // 2, dtype=torch.float64)
        inv_freq = base ** (-2.0 * j / head_dim)
        angles = torch.arange(max_T, dtype=torch.float64)[:, None] * inv_freq[None, :]
        # Not part of the state dict: RoPE has no parameters.
        self.register_buffer("cos", angles.cos().float(), persistent=False)
        self.register_buffer("sin", angles.sin().float(), persistent=False)
        self.base, self.max_T = base, max_T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., T, head_dim), positions 0 .. T-1."""
        T = x.shape[-2]
        if T > self.max_T:
            raise ValueError(f"sequence length {T} exceeds the RoPE cache ({self.max_T})")
        cos, sin = self.cos[:T], self.sin[:T]
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
