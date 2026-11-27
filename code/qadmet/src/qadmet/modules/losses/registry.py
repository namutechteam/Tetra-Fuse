"""Loss registry: per-task functional losses and nn.Module (top-level) losses."""

from __future__ import annotations

from qadmet.core.registry import Registry

# per-task: (preds, targets, mask) → (B, n_tasks) per-task loss tensor
PER_TASK_LOSSES: Registry = Registry("per_task_losses")

# top-level loss: nn.Module — holds learnable parameters/buffers such as log_vars / task_weights.
# At build time, (n_tasks, task_types, task_weights, ...) kwargs are passed in.
LOSSES: Registry = Registry("losses")
