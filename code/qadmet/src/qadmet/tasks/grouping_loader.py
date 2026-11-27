"""Register ``recipes/groupings/*.yaml`` as TaskSets.

Groupings (which task belongs to which group) are externalized to YAML instead of being hardcoded.
Task metadata (type/metric/log_transform) and the canonical task order (``ALL_TASKS``, etc.)
remain in ``tdc_admet.py``, the single source of truth. The YAML holds only groupings.

YAML format::

    name: tdc_admet_22_causal6        # TaskSet name to register
    tasks: tdc_admet_22               # source of the task list and order (task_lists key) or "auto"
    notes: "..."
    groups:
      oral_uptake: [Solubility_AqSolDB, Caco2_Wang, ...]
      ...

``tasks`` set to ``"auto"`` (or omitted) derives the task list and order from the flattened groups
(for subset TaskSets, e.g. 5_sanity). An explicit key forces that canonical order, so 22-variant
keeps the same task order regardless of grouping order, preserving checkpoint/leaderboard parity.
"""

from __future__ import annotations

from typing import Mapping

import yaml

from qadmet.core.paths import recipes_dir
from qadmet.tasks.registry import TaskSet, register_task_set


def _validate_partition(
    name: str, tasks: tuple[str, ...], grouping: Mapping[str, tuple[str, ...]]
) -> None:
    """Verify that the grouping is a partition that covers each task exactly once."""
    covered = [t for ts in grouping.values() for t in ts]
    dupes = sorted({t for t in covered if covered.count(t) > 1})
    if dupes:
        raise ValueError(f"grouping YAML({name}): tasks duplicated across groups = {dupes}")
    if set(covered) != set(tasks):
        missing = sorted(set(tasks) - set(covered))
        extra = sorted(set(covered) - set(tasks))
        raise ValueError(
            f"grouping YAML({name}) does not exactly cover the task list — "
            f"missing={missing}, extra={extra}"
        )


def load_grouping_task_sets(task_lists: Mapping[str, tuple[str, ...]]) -> list[str]:
    """Read all ``recipes/groupings/*.yaml`` files and register them as TaskSets.

    Args:
        task_lists: mapping of canonical task lists that the ``tasks`` field can reference
            (e.g. ``{"tdc_admet_22": ALL_TASKS}``).

    Returns:
        List of registered TaskSet names (in registration order).

    Raises:
        FileNotFoundError: if the groupings directory does not exist.
        KeyError: if ``tasks`` refers to an unknown task_lists key.
        ValueError: if the grouping is not a partition of the task list.
    """
    gdir = recipes_dir() / "groupings"
    if not gdir.is_dir():
        raise FileNotFoundError(f"grouping directory not found: {gdir}")

    registered: list[str] = []
    for path in sorted(gdir.glob("*.yaml")):
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        name = data["name"]
        grouping = {g: tuple(members) for g, members in data["groups"].items()}

        tasks_ref = data.get("tasks", "auto")
        if tasks_ref in (None, "auto"):
            # Derive the task list from the flattened group order (subset TaskSet).
            tasks = tuple(t for ts in grouping.values() for t in ts)
        elif tasks_ref in task_lists:
            tasks = tuple(task_lists[tasks_ref])
        else:
            raise KeyError(
                f"grouping YAML({name}).tasks={tasks_ref!r} is not registered — "
                f"known keys: {sorted(task_lists)} (or 'auto')"
            )

        _validate_partition(name, tasks, grouping)
        register_task_set(
            TaskSet(
                name=name,
                tasks=tasks,
                initial_grouping=grouping,
                notes=data.get("notes", ""),
            )
        )
        registered.append(name)
    return registered
