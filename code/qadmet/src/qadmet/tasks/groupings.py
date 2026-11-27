"""Task grouping helpers.

Grouping format::

    grouping = {"transporter": ("HIA_Hou", "Pgp_Broccatelli", ...), ...}

Provides utilities that convert groupings into a form that training code (GroupedHead, etc.) can use easily.
"""

from __future__ import annotations

from typing import Mapping, Sequence


def task_to_group_index(
    grouping: Mapping[str, Sequence[str]], task_order: Sequence[str]
) -> list[int]:
    """List of group indices (0..G-1) for each task in task_order.

    Why:
        Used by GroupedHead for task -> group routing. Kept as a helper so the same index mapping is used
        consistently in both training and evaluation.

    Raises:
        ValueError: if a task in task_order belongs to no group.
    """
    name_to_idx: dict[str, int] = {}
    for gi, (gname, members) in enumerate(grouping.items()):
        for t in members:
            name_to_idx[t] = gi
    out: list[int] = []
    missing: list[str] = []
    for t in task_order:
        if t not in name_to_idx:
            missing.append(t)
        else:
            out.append(name_to_idx[t])
    if missing:
        raise ValueError(f"Tasks missing from grouping: {missing}")
    return out


def n_groups(grouping: Mapping[str, Sequence[str]]) -> int:
    return len(grouping)


def group_names(grouping: Mapping[str, Sequence[str]]) -> list[str]:
    return list(grouping.keys())
