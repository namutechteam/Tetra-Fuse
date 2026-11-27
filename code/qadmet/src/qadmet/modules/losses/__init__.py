"""Loss modules: per-task functional losses + task weighting (Kendall) + inverse-freq.

Why:
    The BCE/MSE computation, Kendall log_vars regularizer, and inverse-freq task weights
    that were mixed into ``_grouped_loss`` / ``_mixed_loss`` in the legacy ``pipeline_mtl.py``
    are each decomposed into pure-tensor modules, so they can be unit-tested and recombined.

Registry:
    - ``PER_TASK_LOSSES`` : (preds, targets, mask) → (B, n_tasks) functional.
      Looked up by the LossSpec.classification / LossSpec.regression keys.
    - ``LOSSES`` : ``nn.Module`` factory. Holds Kendall log_vars and similar.
      Looked up by the LossSpec.type key. (At build time, ``n_tasks``, ``task_types``, ``task_weights`` are passed in.)

Import-time registration:
    This ``__init__`` imports the functional / mixed_task / single_task / inverse_freq modules
    to trigger their decorators.
"""

from __future__ import annotations

from .registry import LOSSES, PER_TASK_LOSSES  # noqa: F401
from . import functional  # noqa: F401  — registration trigger
from . import mixed_task  # noqa: F401
from . import single_task  # noqa: F401
from . import gradnorm  # noqa: F401
from .mixed_task import MixedTaskUncertaintyLoss, MixedTaskUncertaintyPCGradLoss
from .single_task import SingleTaskLoss
from .gradnorm import MixedTaskGradNormLoss
from .inverse_freq import compute_inverse_freq_weights
from .pcgrad import project_conflicting_gradients, cosine_conflict_rate

__all__ = [
    "LOSSES",
    "PER_TASK_LOSSES",
    "MixedTaskUncertaintyLoss",
    "MixedTaskUncertaintyPCGradLoss",
    "MixedTaskGradNormLoss",
    "SingleTaskLoss",
    "compute_inverse_freq_weights",
    "project_conflicting_gradients",
    "cosine_conflict_rate",
]
