"""Mixed-task (regression + classification) Kendall uncertainty loss — standard formulation.

Formula (Kendall 2018 standard, generalized per task):

    L_total = Σ_k 1[has_data_k] · (reg_var_k / σ²_k) · w_k · L̄_k
              + 0.5 · Σ_k 1[has_data_k] · log σ²_k

    - L̄_k = per-task **mean** loss of task k over its valid samples (+ sample_weight).
    - reg_var_k = 0.5 if "regression", 1.0 if "classification" (Kendall 2018).
    - L_{i,k} = MSE (reg) or BCE-with-logits (clf), reduction=none. PER_TASK_LOSSES
      computes after replacing NaN target cells with 0, so the mask multiplication is handled in this class.

Why (differences from the legacy ``_grouped_loss`` / ``_mixed_loss``):

    The legacy code (a) divided ``weighted.sum() / n_valid`` by the total number of valid cells, so
    differences in the number of valid samples per task dominated, and (b) used
    ``reg_term / n_active_tasks``, an averaging over tasks that does not appear in the Kendall 2018
    formula. The formula here corrects both non-standard reductions to the standard form
    (per-task mean + plain sum of the regularization term).
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .functional import per_task_loss_dispatch
from .registry import LOSSES


@LOSSES.register("mixed_task_uncertainty")
class MixedTaskUncertaintyLoss(nn.Module):
    """Mixed-task Kendall-weighted loss (standard formulation).

    Args:
        n_tasks: Number of tasks (== len(task_types)).
        task_types: "regression" | "classification" label of each task.
        task_weights: (n_tasks,) inverse-freq weights. If None, 1.
        classification: PER_TASK_LOSSES key for the classification functional.
        regression: PER_TASK_LOSSES key for the regression functional.

    Forward:
        preds (B, n_tasks): regression columns are scaled, classification columns are logits.
        targets (B, n_tasks): NaN allowed (handled automatically by the mask).
        sample_weights (B,) or None: per-sample weights — applied to both the numerator and denominator of the per-task mean.
        Returns: scalar loss.

    Note:
        Indexing ``log_vars`` by ``task_has_data`` automatically excludes gradients of dead tasks
        (all rows NaN). ``task_denom = valid.sum(dim=0).clamp(min=1)`` keeps the division safe.
        The ``log_var_min`` floor blocks σ→0 blow-up (precision divergence).
    """

    def __init__(
        self,
        n_tasks: int,
        task_types: list[str],
        task_weights: Tensor | None = None,
        classification: str = "bce_with_logits",
        regression: str = "masked_mse",
        log_var_min: float = -1.0,
        freeze_log_vars: bool = False,
    ) -> None:
        super().__init__()
        if len(task_types) != n_tasks:
            raise ValueError(f"len(task_types)={len(task_types)} != n_tasks={n_tasks}")
        self.n_tasks = n_tasks
        self.task_types = list(task_types)
        self.classification_key = classification
        self.regression_key = regression
        self.log_var_min = float(log_var_min)
        self.freeze_log_vars = bool(freeze_log_vars)

        self.log_vars = nn.Parameter(torch.zeros(n_tasks))
        if self.freeze_log_vars:
            # Disable learning of Kendall σ — fixed σ=1 (precision=1).
            # The formula reduces to a simple inverse-freq weighted sum.
            self.log_vars.requires_grad_(False)
        reg_var = torch.tensor(
            [0.5 if t == "regression" else 1.0 for t in task_types],
            dtype=torch.float32,
        )
        self.register_buffer("reg_var_per_task", reg_var)

        if task_weights is None:
            tw = torch.ones(n_tasks, dtype=torch.float32)
        else:
            tw = (
                task_weights
                if isinstance(task_weights, Tensor)
                else torch.as_tensor(task_weights, dtype=torch.float32)
            )
        self.register_buffer("task_weights_buf", tw.to(torch.float32))

    # ---- public components (shared by the PCGrad / diagnostic paths) ---------------------------------

    def _compute_components(
        self,
        preds: Tensor,
        targets: Tensor,
        sample_weights: Tensor | None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Internal steps of forward (reused in the PCGrad path).

        Returns:
            task_loss: (K,) per-task **mean** loss (graph preserved, no weighting applied).
            weighted_task: (K,) per-task loss after Kendall weighting (graph preserved).
                = reg_var · (1/σ²) · task_weight · L̄_k.
            log_var_reg: scalar 0.5 Σ log σ² (includes the learnable ``log_vars`` graph).
            task_has_data: (K,) bool — dead tasks (all rows NaN) are False.
        """
        if preds.shape != targets.shape:
            raise ValueError(f"preds/targets shape mismatch: {preds.shape} vs {targets.shape}")
        if preds.size(1) != self.n_tasks:
            raise ValueError(f"preds.size(1)={preds.size(1)} != n_tasks={self.n_tasks}")

        mask = targets.isfinite()                                    # (B, K)
        per_task = per_task_loss_dispatch(                           # (B, K) — NaN→0 handled internally
            preds, targets, self.task_types,
            classification_key=self.classification_key,
            regression_key=self.regression_key,
        )

        valid = mask.to(per_task.dtype)                              # (B, K)
        if sample_weights is not None:
            valid = valid * sample_weights.to(per_task.dtype).view(-1, 1)

        task_has_data = mask.any(dim=0)                              # (K,)
        task_denom = valid.sum(dim=0).clamp(min=1)                   # (K,)
        task_loss = (per_task * valid).sum(dim=0) / task_denom       # (K,) per-task mean
        self._last_task_loss = task_loss.detach()                    # side-car for diagnostics

        # log_var floor: blocks σ→0 blow-up.
        safe_log_vars = self.log_vars.clamp(min=self.log_var_min)
        precision = torch.exp(-safe_log_vars)                        # (K,) 1/σ²
        weighted_task = (
            self.reg_var_per_task * precision
            * self.task_weights_buf * task_loss
        )                                                            # (K,)
        # Set the weighted term of dead tasks to 0 — keeps autograd.grad calls safe.
        weighted_task = weighted_task * task_has_data.to(weighted_task.dtype)
        log_var_reg = 0.5 * (safe_log_vars * task_has_data.to(safe_log_vars.dtype)).sum()
        return task_loss, weighted_task, log_var_reg, task_has_data

    def weighted_per_task_losses(
        self,
        preds: Tensor,
        targets: Tensor,
        sample_weights: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """For the PCGrad path: Kendall-weighted per-task loss vector + log_var regularizer.

        Why:
            PCGrad needs per-task gradients separately, so it must not reduce immediately via
            ``weighted[task_has_data].sum()`` as ``forward`` does. This method separates the
            (K,) vector, the (scalar) regularizer, and the dead-task mask, and is used by
            ``MultitaskLitModule._pcgrad_training_step`` for K calls to ``autograd.grad``.

        Returns:
            weighted_task: (K,) — dead tasks are masked to 0.
            log_var_reg: 0.5 Σ log σ² (includes the learnable ``log_vars`` graph).
            task_has_data: (K,) bool — used to decide whether to skip autograd.grad.
        """
        _, weighted_task, log_var_reg, task_has_data = self._compute_components(
            preds, targets, sample_weights
        )
        return weighted_task, log_var_reg, task_has_data

    def forward(
        self,
        preds: Tensor,
        targets: Tensor,
        sample_weights: Tensor | None = None,
    ) -> Tensor:
        _, weighted_task, log_var_reg, _task_has_data = self._compute_components(
            preds, targets, sample_weights
        )
        return weighted_task.sum() + log_var_reg


@LOSSES.register("mixed_task_uncertainty_pcgrad")
class MixedTaskUncertaintyPCGradLoss(MixedTaskUncertaintyLoss):
    """Kendall UW + PCGrad sentinel.

    The loss-level definition is 100% identical to ``MixedTaskUncertaintyLoss``.
    This subclass is a marker that records the PCGrad activation signal in the manifest
    via ``LossSpec.type``. ``MultitaskLitModule`` branches to the PCGrad training_step by
    isinstance / type-name checks.

    Why subclass (instead of an optional kwarg):
        - Looking only at ``loss.type`` in the manifest immediately shows "PCGrad on/off".
        - Keeps the frozen LossSpec data model as-is (no need to add or validate kwargs keys).
        - Consistent with the pattern where Kendall UW and GradNorm each have a manual_optimization branch.

    Kwargs (flow in from LossSpec.kwargs):
        log_var_min: σ→0 floor (same as Kendall, default -1.0).
        freeze_log_vars: Turn off σ learning (same as Kendall, default False).
        pcgrad_scope: "trunk" (default) — apply PCGrad projection only to the parameters of
            backbone + fusion + extra_backbones. "all" — everything including the head.
            LitModule reads this value to determine the shared-parameter set.
        pcgrad_eps: Prevents division by zero (default 1e-12).
        uniform_weight: If True, Kendall UW is removed entirely and the loss runs in **PCGrad-only** mode.
            All reg_var values (0.5 for reg / 1.0 for clf) are flattened to 1.0 and σ is fixed
            to 1 (forces freeze_log_vars), so the log_var regularizer = 0 → weighted_L_k = L̄_k.
            In other words, only gradient surgery is applied to the per-task losses weighted uniformly
            across all tasks. For the "Kendall UW + PCGrad" vs "PCGrad only" ablation (default False).
    """

    def __init__(
        self,
        n_tasks: int,
        task_types: list[str],
        task_weights: Tensor | None = None,
        classification: str = "bce_with_logits",
        regression: str = "masked_mae",
        log_var_min: float = -1.0,
        freeze_log_vars: bool = False,
        pcgrad_scope: str = "trunk",
        pcgrad_eps: float = 1e-12,
        uniform_weight: bool = False,
    ) -> None:
        if uniform_weight:
            # PCGrad only: σ=1 fixed (precision=1, log_var_reg=0). Removes the learning degree of freedom.
            freeze_log_vars = True
        super().__init__(
            n_tasks=n_tasks,
            task_types=task_types,
            task_weights=task_weights,
            classification=classification,
            regression=regression,
            log_var_min=log_var_min,
            freeze_log_vars=freeze_log_vars,
        )
        if pcgrad_scope not in ("trunk", "all"):
            raise ValueError(
                f"pcgrad_scope must be 'trunk' | 'all' — received: {pcgrad_scope!r}"
            )
        self.pcgrad_scope = pcgrad_scope
        self.pcgrad_eps = float(pcgrad_eps)
        self.uniform_weight = bool(uniform_weight)
        if uniform_weight:
            # Flatten reg_var (0.5/1.0) → uniform weighting across all tasks. Buffer kept in place.
            self.reg_var_per_task.fill_(1.0)
