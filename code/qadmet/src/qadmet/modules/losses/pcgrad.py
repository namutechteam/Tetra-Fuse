"""PCGrad gradient projection (Yu et al. 2020, NeurIPS).

Standard algorithm — takes per-task gradients computed with the loss-level weights set by
Kendall UW, and removes conflicting directions between tasks (negative cosine)::

    for k in 1..K:
        g_k ← flatten(∇_θ L_k^weighted)
    for k in random_order:
        for j ≠ k in random_order:
            if g_k · g_j < 0:
                g_k ← g_k - (g_k · g_j / ‖g_j‖²) g_j   # project onto the normal plane of j
    g_total ← Σ_k g_k

This module operates orthogonally to the Kendall UW path. It assumes that the task weights
decided by Kendall are already reflected in the input gradients (lit_module calls
``autograd.grad`` K times on ``weighted_per_task_losses`` to build ``grads_per_task``).

Why pure-function:
    PCGrad is a stateless algorithm (no learnable parameters). There is no reason to wrap it
    in a class; ``MultitaskLitModule`` calls it directly inside manual optimization.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _flatten_grads(
    grads_per_task: list[list[Tensor | None]],
    shapes: list[torch.Size],
) -> list[Tensor]:
    """Per task (list of parameter tensors) → per task (D,) flattened tensor.

    ``None`` gradients (results of autograd.grad with allow_unused=True, or dead tasks)
    are replaced with zero tensors so the same layout is preserved.
    """
    flat_per_task: list[Tensor] = []
    for grads in grads_per_task:
        parts: list[Tensor] = []
        for g, shape in zip(grads, shapes):
            if g is None:
                # dead task / requires_grad=False: fill with zeros of the same shape to keep the layout.
                parts.append(torch.zeros(int(torch.tensor(shape).prod()), device=_first_device(grads_per_task)))
            else:
                parts.append(g.reshape(-1))
        flat_per_task.append(torch.cat(parts, dim=0) if parts else torch.zeros(0))
    return flat_per_task


def _first_device(grads_per_task: list[list[Tensor | None]]) -> torch.device:
    for grads in grads_per_task:
        for g in grads:
            if g is not None:
                return g.device
    return torch.device("cpu")


def _unflatten_to_shapes(
    flat: Tensor, shapes: list[torch.Size]
) -> list[Tensor]:
    out: list[Tensor] = []
    offset = 0
    for shape in shapes:
        n = int(torch.tensor(shape).prod()) if len(shape) > 0 else 1
        out.append(flat[offset : offset + n].reshape(shape))
        offset += n
    return out


def project_conflicting_gradients(
    grads_per_task: list[list[Tensor | None]],
    shapes: list[torch.Size],
    *,
    valid_task: list[bool] | None = None,
    eps: float = 1e-12,
    generator: torch.Generator | None = None,
) -> list[Tensor]:
    """Summed shared-parameter gradients after PCGrad projection (a list per parameter shape).

    Args:
        grads_per_task: ``grads_per_task[k][i]`` = gradient of shared param i for task k.
            ``None`` is allowed (autograd.grad allow_unused, dead task).
        shapes: ``shape`` of each shared param. Used to restore ``None`` as zero tensors.
        valid_task: Length-K bool — tasks with False are treated as zero gradient and do not
            participate in the projection of other tasks. If None, only tasks with grad norm > 0 are used.
        eps: Denominator clamp.
        generator: Seed for ``torch.randperm``. If None, the global RNG is used.

    Returns:
        list[Tensor] — PCGrad gradient per shared param (original shape).
    """
    K = len(grads_per_task)
    if K == 0:
        return [torch.zeros(shape) for shape in shapes]

    flat = _flatten_grads(grads_per_task, shapes)
    # validity: the explicit valid_task, or ‖g_k‖>0.
    if valid_task is None:
        valid_task = [bool(g.pow(2).sum().sqrt().item() > eps) for g in flat]
    valid_idx = [k for k in range(K) if valid_task[k]]
    if not valid_idx:
        # all tasks are dead — zero gradient.
        return [torch.zeros(shape, device=flat[0].device, dtype=flat[0].dtype) for shape in shapes]

    device = flat[0].device

    # PCGrad: compare each task k's g_k against all j (j∈valid_idx, j≠k) and remove projections on conflicts (<0).
    # The order of j is random — the Yu et al. standard.
    pc_flat: list[Tensor] = [flat[k].clone() for k in range(K)]
    for k in valid_idx:
        # shuffle the order of j (excluding k itself)
        others = torch.tensor([j for j in valid_idx if j != k], device=device)
        if others.numel() == 0:
            continue
        perm = torch.randperm(others.numel(), generator=generator, device=device)
        for pos in perm.tolist():
            j = int(others[pos].item())
            g_j = flat[j]              # original (does not depend on other tasks' projections — standard)
            dot = (pc_flat[k] * g_j).sum()
            if dot.item() < 0.0:
                denom = g_j.pow(2).sum().clamp_min(eps)
                pc_flat[k] = pc_flat[k] - (dot / denom) * g_j

    # sum (Yu et al. default — sum rather than mean: the Kendall weights already set the scale).
    total_flat = torch.zeros_like(pc_flat[0])
    for k in valid_idx:
        total_flat = total_flat + pc_flat[k]

    return _unflatten_to_shapes(total_flat, shapes)


def cosine_conflict_rate(
    grads_per_task: list[list[Tensor | None]],
    shapes: list[torch.Size],
    *,
    valid_task: list[bool] | None = None,
    eps: float = 1e-12,
) -> tuple[float, float]:
    """Diagnostic signal: fraction of all (k, j) pairs with cos < 0, and the mean cosine.

    Makes it possible to log, at epoch level, how many conflicts PCGrad actually projected away.
    """
    flat = _flatten_grads(grads_per_task, shapes)
    K = len(flat)
    if valid_task is None:
        valid_task = [bool(g.pow(2).sum().sqrt().item() > eps) for g in flat]
    valid_idx = [k for k in range(K) if valid_task[k]]
    if len(valid_idx) < 2:
        return 0.0, 0.0
    cosines: list[float] = []
    n_conflict = 0
    for i in range(len(valid_idx)):
        for j in range(i + 1, len(valid_idx)):
            a, b = flat[valid_idx[i]], flat[valid_idx[j]]
            na = a.pow(2).sum().sqrt().clamp_min(eps)
            nb = b.pow(2).sum().sqrt().clamp_min(eps)
            c = float(((a * b).sum() / (na * nb)).item())
            cosines.append(c)
            if c < 0.0:
                n_conflict += 1
    return n_conflict / len(cosines), sum(cosines) / len(cosines)
