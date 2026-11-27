"""MLPEmbeddingBackbone — passes precomputed embedding vectors through unchanged (or through a Linear projection).

Passthrough backbone for frozen-backbone ablations. It takes the precomputed embedding
``(B, input_dim)`` of one modality as input, and projects it as Identity when output_dim is
absent or equal to input_dim, or as Linear(input_dim, output_dim) otherwise.

Note:
    The ``output_dim`` attribute is read by lit_module, so it must always be set (chemeleon.py convention).
    train.py injects ``d_xd``, which is accepted and ignored (embedding-only passthrough).
"""

from __future__ import annotations

from torch import Tensor, nn

from .registry import BACKBONES


@BACKBONES.register("mlp_embedding")
class MLPEmbeddingBackbone(nn.Module):
    """Precomputed embedding (B, input_dim) → Identity or Linear projection.

    Args:
        input_dim: Input embedding dimension.
        output_dim: Output dimension. If None or equal to input_dim, Identity.
        d_xd: Injected by train.py — ignored (embedding-only passthrough).

    Attributes:
        output_dim: Output dimension (read by lit_module).
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int | None = None,
        d_xd: int = 0,
        **kwargs,
    ) -> None:
        super().__init__()
        if output_dim is None or output_dim == input_dim:
            self.net: nn.Module = nn.Identity()
            self.output_dim = input_dim
        else:
            self.net = nn.Linear(input_dim, output_dim)
            self.output_dim = output_dim

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)
