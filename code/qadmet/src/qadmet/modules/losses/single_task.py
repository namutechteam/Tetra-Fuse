"""Single-task loss — thin wrapper for STL training.

The legacy STL code (``run_stl_dmpnn_rdkit.py``, ``run_stl_molformer_lora.py``,
``run_stl_unimol2_lora.py``) called ``F.binary_cross_entropy_with_logits`` or
``F.mse_loss`` directly per task. This module folds that behavior into the ``LOSSES``
registry entry ``"single_task"``, so STL runners can build the same loss from a single
``LossSpec(type="single_task")``.

Why:
    The STL path uses the same ``MultitaskLitModule`` interface as the MTL Kendall/mixed loss.
    Enforces n_tasks=1, NaN-safe masking, and sample_weights support.
"""

from __future__ import annotations

from torch import Tensor, nn

from .registry import LOSSES, PER_TASK_LOSSES


@LOSSES.register("single_task")
class SingleTaskLoss(nn.Module):
    """Thin loss wrapper for single-task learning.

    Args:
        task_type: ``"regression"`` | ``"classification"``.
        classification: PER_TASK_LOSSES key for classification (default ``"bce_with_logits"``).
        regression: PER_TASK_LOSSES key for regression (default ``"masked_mse"`` — equivalent to the legacy STL MSE).

    Forward:
        preds (B, 1): scaled space for regression, logits for classification.
        targets (B, 1): NaN allowed — finite mask is applied automatically.
        sample_weights (B,) | None.
        Returns: scalar mean loss.
    """

    def __init__(
        self,
        task_type: str,
        classification: str = "bce_with_logits",
        regression: str = "masked_mse",
    ) -> None:
        super().__init__()
        if task_type not in ("regression", "classification"):
            raise ValueError(
                f"task_type must be 'regression' or 'classification': {task_type!r}"
            )
        self.task_type = task_type
        self.classification_key = classification
        self.regression_key = regression
        self._fn_key = regression if task_type == "regression" else classification
        # fail fast if the registration is missing.
        _ = PER_TASK_LOSSES.get(self._fn_key)

    def forward(
        self,
        preds: Tensor,
        targets: Tensor,
        sample_weights: Tensor | None = None,
    ) -> Tensor:
        if preds.shape != targets.shape:
            raise ValueError(
                f"preds/targets shape mismatch: {preds.shape} vs {targets.shape}"
            )
        if preds.size(1) != 1:
            raise ValueError(
                f"single_task supports only n_tasks=1 (received: {preds.size(1)})"
            )
        fn = PER_TASK_LOSSES.get(self._fn_key)
        per_elem = fn(preds, targets)  # (B, 1), reduction=none
        mask = targets.isfinite()
        per_elem = per_elem * mask.to(per_elem.dtype)
        if sample_weights is not None:
            per_elem = per_elem * sample_weights.to(per_elem.dtype).view(-1, 1)
        denom = mask.sum().clamp(min=1)
        return per_elem.sum() / denom
