"""ConcatFusion — concatenate modality embeddings as-is, then apply a linear projection.

When K=1 this is a single projection. alpha has no meaning, but a uniform 1/K is returned to keep the interface consistent.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .registry import FUSIONS


@FUSIONS.register("concat")
class ConcatFusion(nn.Module):
    """concat → Linear(sum(input_dims), output_dim).

    Why:
        The simplest baseline. Similar to AttentionFusion's K=1 behavior, but with multiple
        modalities the projection is not split and is applied once to the concatenated input.
    """

    def __init__(self, input_dims: list[int], output_dim: int = 300) -> None:
        super().__init__()
        self.K = len(input_dims)
        self.output_dim = output_dim
        if self.K == 0:
            raise ValueError("ConcatFusion requires at least one input.")
        self.proj = nn.Linear(sum(input_dims), output_dim)

    def forward(self, embeddings: list[Tensor]) -> tuple[Tensor, Tensor]:
        if len(embeddings) != self.K:
            raise ValueError(f"K={self.K} embeddings required, received: {len(embeddings)}")
        cat = torch.cat(embeddings, dim=-1)
        z = self.proj(cat)
        alpha = torch.full((z.size(0), self.K), 1.0 / self.K, device=z.device)
        return z, alpha
