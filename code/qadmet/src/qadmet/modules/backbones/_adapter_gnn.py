"""AdapterGNNBlock — paper-faithful AdapterGNN (Li et al., AAAI'24).

Paper Eq. (7):
    A(x) = BN(W_up(ReLU(W_down(x))))

This implementation additionally multiplies by a learnable scalar ``s`` (=γ, init=0) on return:

    forward(x) = s · BN(W_up(ReLU(W_down(x))))

That is, there is **no internal residual**. The parallel-branch sum of paper Eq. (8):

    h_l = BN(MLP(MP(x_l))) + s1·A1(x_l) + s2·A2(MP(x_l))

is implemented in the backbone's forward by element-wise adding the frozen path and the two
adapter outputs. The adapter returns only ``s·A(x)`` (= delta), and the caller performs the residual sum.

Design points:
    - BN1d(d) — per the paper, BN is preferable to LN for mitigating graph over-smoothing.
    - ``s`` (=γ, learnable scalar, init=0) — preserves the backbone-only distribution early in training,
      and lets the model gate the task-knowledge ratio dynamically (mitigates catastrophic forgetting).
    - The ``up.weight`` zero-init is not used (initial output 0 is guaranteed by γ=0 alone).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


class AdapterGNNBlock(nn.Module):
    """Paper-faithful AdapterGNN bottleneck (NO internal residual).

    Args:
        d: input/output feature dim (frozen backbone hidden dim).
        r: bottleneck dim (usually much smaller than d).
        dropout: Dropout probability applied right after BN+scale.

    Attributes:
        d, r, gamma (learnable scalar ``s``, init=0).
    """

    def __init__(self, d: int, r: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.d = d
        self.r = r

        self.down = nn.Linear(d, r)
        self.act = nn.ReLU()
        self.up = nn.Linear(r, d)
        self.bn = nn.BatchNorm1d(d)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        """Compute ``s · BN(W_up(ReLU(W_down(x))))`` (NO residual added).

        Args:
            x: ``(*, d)`` — any shape whose last axis is ``d``. For ``BatchNorm1d`` compatibility,
                it is reshaped internally to ``(N, d)`` and then restored to the original shape.

        Returns:
            ``s · A(x)`` (same shape as ``x``). The caller sums it element-wise with the frozen path.
        """
        orig_shape = x.shape
        if x.dim() != 2:
            x_flat = x.reshape(-1, self.d)
        else:
            x_flat = x

        z = self.down(x_flat)
        z = self.act(z)
        z = self.up(z)
        z = self.bn(z)
        z = self.gamma * z
        z = self.drop(z)

        if z.shape != orig_shape:
            z = z.reshape(orig_shape)
        return z
