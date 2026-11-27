"""DMPNNBackbone — wrapper around chemprop ``BondMessagePassing + NormAggregation``.

Only the mp/agg part of the legacy ``pipeline_mtl.build_mtl_mpnn`` (lines 1218-1365) is split out.
The predictor is handled by an external head, so a dummy ``RegressionFFN`` is supplied to build the
chemprop ``MPNN`` instance; training and inference only call ``fingerprint(bmg, V_d, X_d)``.

Why dummy predictor:
    The chemprop ``MPNN`` constructor requires a predictor. In the new design the head/loss are
    assembled externally, so the predictor is not used.

Lazy import:
    chemprop is a heavy package that takes about 0.5 to 1 second to import, so it is imported only
    inside ``__init__`` (it is not imported when the registration decorator runs).
"""

from __future__ import annotations

from torch import Tensor, nn

from .registry import BACKBONES


@BACKBONES.register("dmpnn")
class DMPNNBackbone(nn.Module):
    """D-MPNN graph encoder (outputs the post-aggregation fingerprint).

    Args:
        d_h: Hidden dim. Output dimension of message passing.
        depth: Number of message passing steps.
        dropout: Node/edge dropout.
        d_v: Atom feature dimension (chemprop default 72).
        d_e: Bond feature dimension (chemprop default 14).
        agg_norm: ``NormAggregation`` normalization constant (default 100.0).
        d_xd: Dimension of additional descriptors concatenated to the output
            (when forward's X_d is not None). Used only for the output_dim calculation.

    Note:
        The ``X_d`` argument of forward is handled directly by chemprop ``MPNN.fingerprint``.
        In the new design, where multiple modalities are combined in fusion, it is usually called
        with ``X_d=None`` and descriptors are routed through a separate fusion branch.
    """

    def __init__(
        self,
        d_h: int = 300,
        depth: int = 3,
        dropout: float = 0.0,
        d_v: int = 72,
        d_e: int = 14,
        agg_norm: float = 100.0,
        d_xd: int = 0,
    ) -> None:
        super().__init__()
        from chemprop.models import MPNN
        from chemprop.nn import BondMessagePassing, NormAggregation
        from chemprop.nn.predictors import RegressionFFN

        mp = BondMessagePassing(d_v=d_v, d_e=d_e, d_h=d_h, depth=depth, dropout=dropout)
        agg = NormAggregation(norm=agg_norm)
        dummy_predictor = RegressionFFN(
            n_tasks=1, input_dim=1, hidden_dim=4, n_layers=1,
        )
        self._mpnn = MPNN(
            message_passing=mp,
            agg=agg,
            predictor=dummy_predictor,
            batch_norm=False,
        )
        self.d_h = d_h
        self.d_xd = d_xd
        self.output_dim = d_h + d_xd

    def forward(self, bmg, V_d: Tensor | None = None, X_d: Tensor | None = None) -> Tensor:
        return self._mpnn.fingerprint(bmg, V_d, X_d)
