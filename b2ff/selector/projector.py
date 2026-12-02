from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


def masked_mean(sequence: torch.Tensor, mask: Optional[torch.Tensor], dim: int = 1) -> torch.Tensor:
    if mask is None:
        return sequence.mean(dim=dim)
    mask = mask.to(dtype=sequence.dtype)
    while mask.ndim < sequence.ndim:
        mask = mask.unsqueeze(-1)
    denom = mask.sum(dim=dim).clamp(min=1.0)
    return (sequence * mask).sum(dim=dim) / denom


def build_pairwise_features(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    if lhs.shape != rhs.shape:
        raise ValueError(f"Pairwise feature tensors must have the same shape, got {tuple(lhs.shape)} vs {tuple(rhs.shape)}")
    return torch.cat([lhs, rhs], dim=-1)


class TokenProjector(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        *,
        projector_hidden_dim: int = 0,
        dropout: float = 0.0,
        use_two_layer: bool = True,
    ) -> None:
        super().__init__()
        inner_dim = int(projector_hidden_dim) if int(projector_hidden_dim) > 0 else int(hidden_dim)
        if use_two_layer:
            self.net = nn.Sequential(
                nn.LayerNorm(int(input_dim)),
                nn.Linear(int(input_dim), inner_dim),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(inner_dim, int(hidden_dim)),
                nn.LayerNorm(int(hidden_dim)),
            )
        else:
            self.net = nn.Sequential(
                nn.LayerNorm(int(input_dim)),
                nn.Linear(int(input_dim), int(hidden_dim)),
                nn.LayerNorm(int(hidden_dim)),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class StepProjector(nn.Module):
    """
    Single-step projector used after frozen visual feature extraction.

    This mirrors the intended proxy-task step encoder structure:
      LayerNorm -> Linear -> GELU -> Linear -> GELU
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        *,
        hidden_dim: int = 512,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(int(input_dim)),
            nn.Linear(int(input_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), int(output_dim)),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class PairProjector(nn.Module):
    """
    Pairwise projector operating on two step representations.

    Expected input feature is
      [lhs ; rhs]
    where lhs/rhs already live in the shared step representation space.
    """

    def __init__(
        self,
        step_dim: int,
        output_dim: int,
        *,
        hidden_dim: int = 512,
        use_two_layer: bool = False,
    ) -> None:
        super().__init__()
        input_dim = int(step_dim) * 2
        if bool(use_two_layer):
            self.net = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, int(hidden_dim)),
                nn.GELU(),
                nn.Linear(int(hidden_dim), int(output_dim)),
                nn.GELU(),
            )
        else:
            self.net = nn.Sequential(
                nn.LayerNorm(input_dim),
                nn.Linear(input_dim, int(hidden_dim)),
                nn.GELU(),
                nn.Linear(int(hidden_dim), int(hidden_dim)),
                nn.GELU(),
                nn.Linear(int(hidden_dim), int(output_dim)),
                nn.GELU(),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
