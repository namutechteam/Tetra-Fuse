"""TaskRegistry: stores the metadata of one task (type, metric, log-transform flag, etc.).

A TaskSet is a bundle of tasks plus a grouping definition. Recipes refer to it through
``dataset.name`` (e.g. ``tdc_admet_22``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from qadmet.core.registry import Registry


@dataclass(frozen=True)
class Task:
    """Metadata for one ADMET task.

    Attributes:
        name: TDC dataset name (e.g. "Caco2_Wang"). Key for leaderboard and checkpoints.
        type: "classification" | "regression".
        metric: metric key passed to TDC group.evaluate_many() (e.g. "mae", "auroc").
        log_transform: if True, apply ``np.log1p`` before training (used for heavy-tailed regression).
        unit: physical unit of the label, as the prediction is returned. Empty when unknown.
            This is the single source of truth for the ``unit`` column of
            ``qadmet.inference.predict_smiles``; a prediction printed without it
            cannot be read (-4.4 is 4e-5 cm/s for Caco2, not 4.4 cm/s). Note it
            describes the label *as trained on*, which is not always TDC's own
            table: TDC lists Caco2_Wang as "cm/s", but every one of its 910
            labels is negative, so the values are log10(cm/s).
        notes: free-form notes.
    """

    name: str
    type: str
    metric: str
    log_transform: bool = False
    unit: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        if self.type not in ("classification", "regression"):
            raise ValueError(f"Task.type must be classification|regression: {self.type!r}")


@dataclass(frozen=True)
class TaskSet:
    """Bundle of tasks plus an optional grouping definition.

    The grouping is a ``{group_name: [task_name, ...]}`` mapping. Dynamic grouping strategies such as learned_grouping
    use ``initial_grouping`` as their starting point.
    """

    name: str
    tasks: tuple[str, ...]
    initial_grouping: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    notes: str = ""

    def get_tasks(self) -> tuple[Task, ...]:
        return tuple(TASK_REGISTRY.get(t) for t in self.tasks)

    def task_types(self) -> list[str]:
        return [TASK_REGISTRY.get(t).type for t in self.tasks]

    def classification_tasks(self) -> list[str]:
        return [t for t in self.tasks if TASK_REGISTRY.get(t).type == "classification"]

    def regression_tasks(self) -> list[str]:
        return [t for t in self.tasks if TASK_REGISTRY.get(t).type == "regression"]

    def log_transform_tasks(self) -> list[str]:
        return [t for t in self.tasks if TASK_REGISTRY.get(t).log_transform]

    def metric_for(self, task_name: str) -> str:
        return TASK_REGISTRY.get(task_name).metric


TASK_REGISTRY: Registry[Task] = Registry("tasks")
TASK_SETS: Registry[TaskSet] = Registry("task_sets")


def register_task(task: Task) -> Task:
    """Register a Task instance and return it."""
    TASK_REGISTRY.register(task.name)(task)  # type: ignore[arg-type]
    return task


def register_task_set(ts: TaskSet) -> TaskSet:
    TASK_SETS.register(ts.name)(ts)  # type: ignore[arg-type]
    return ts


def resolve_task_types(task_names: Sequence[str]) -> list[str]:
    """Name list -> type list (raises ValueError if a name is not registered)."""
    return [TASK_REGISTRY.get(t).type for t in task_names]
