"""TaskRegistry: stores the metadata of one task (type, metric, log-transform flag, etc.).

A TaskSet is a bundle of tasks plus a grouping definition. Recipes refer to it through
``dataset.name`` (e.g. ``tdc_admet_22``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

from qadmet.core.registry import Registry


#: What each ``Task.unit`` string actually means, in one sentence.
#:
#: Why this exists: ``unit`` is a terse label ("log10(cm/s)"), and a terse label is
#: not enough to read a number. A reader who takes Caco2_Wang -4.4 for 4.4 cm/s is
#: out by five orders of magnitude, and one who takes PPBR_AZ 94.7 for a fraction is
#: out by a hundred. Keyed by the unit string rather than by task name so that the
#: thirteen classifiers share one entry instead of thirteen copies of it.
#:
#: This is the single source of truth for the meaning. ``register_task`` refuses a
#: task whose unit has no entry here, so a new endpoint cannot arrive with a unit
#: that nobody has explained.
UNIT_MEANING: dict[str, str] = {
    "probability": (
        "Model output between 0 and 1, read as the probability that the compound "
        "has the property this endpoint is named for (the positive class of the "
        "training labels). It is not a measured quantity and not a percentage, and "
        "0.5 is a decision threshold someone chose, not a measurement."
    ),
    "log10(cm/s)": (
        "Base-10 logarithm of the permeability coefficient across a Caco-2 cell "
        "monolayer, that coefficient being in centimetres per second. Every value "
        "is negative because the coefficient is far below 1 cm/s: -4.4 means "
        "10^-4.4 = 4.0e-5 cm/s, not 4.4 cm/s. Note that TDC's benchmark table "
        "titles this endpoint 'effective permeability' while the underlying data "
        "(Wang et al. 2016) is apparent permeability, Papp."
    ),
    "log-ratio (logD7.4)": (
        "Base-10 logarithm of the octanol/water distribution coefficient measured "
        "at pH 7.4. Both sides of the ratio are concentrations, so the value itself "
        "carries no physical unit. Unlike logP it includes whatever fraction of the "
        "molecule is ionised at pH 7.4, which is why the pH is part of the name."
    ),
    "log mol/L": (
        "Base-10 logarithm of the aqueous solubility in moles per litre, so -4 "
        "means 1e-4 mol/L. To get mg/mL multiply the de-logged value by the "
        "molecular weight: mg/mL = 10^value * MW."
    ),
    "% bound": (
        "Percentage of the drug in plasma that is bound to plasma protein, on a "
        "0-100 scale and not a 0-1 fraction: 94.7 means 94.7 % bound. The unbound "
        "(free) fraction that PK equations ask for is fu,p = (100 - value) / 100."
    ),
    "L/kg": (
        "Steady-state volume of distribution divided by body weight, in litres per "
        "kilogram. It is an apparent volume - the proportionality constant between "
        "plasma concentration and the total amount in the body - so it can exceed "
        "any real body volume when the drug concentrates in tissue."
    ),
    "hr": (
        "Terminal elimination half-life in hours: the time the plasma concentration "
        "takes to fall by half once the terminal log-linear phase is reached. It is "
        "reported on a linear scale even though the model trains on log1p of it."
    ),
    "uL/min/10^6 cells": (
        "In vitro intrinsic clearance measured in suspended human hepatocytes: "
        "microlitres of incubation volume cleared per minute, per one million cells. "
        "Turning it into a whole-body clearance needs a scaling factor (hepatocytes "
        "per gram of liver) and the liver weight; the number alone is not an in vivo "
        "clearance."
    ),
    "mL/min/g": (
        "In vitro intrinsic clearance measured in human liver microsomes: "
        "millilitres cleared per minute, per gram of microsomal protein. The "
        "denominator differs from the hepatocyte assay above (protein mass, not cell "
        "count), so the two Clearance_* endpoints sit on different scales and must "
        "not be compared or pooled."
    ),
    "log(1/(mol/kg))": (
        "Negative base-10 logarithm of the acute oral LD50 expressed in moles per "
        "kilogram of body weight, i.e. -log10(LD50 in mol/kg). Larger means more "
        "toxic, because a smaller lethal dose produces a larger value."
    ),
}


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
            What the string means in words is in :data:`UNIT_MEANING`, keyed by
            this same string; :meth:`unit_meaning` looks it up.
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

    @property
    def unit_meaning(self) -> str:
        """One sentence on what this task's unit means. Empty when no unit is set."""
        return UNIT_MEANING.get(self.unit, "")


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
    """Register a Task instance and return it.

    Refuses a task that carries a unit nobody has explained. Counting from the
    task side only ("does every explained unit get used?") would let a new
    endpoint ship a unit string with no meaning attached, which is how a terse
    label becomes an unreadable number.
    """
    if task.unit and task.unit not in UNIT_MEANING:
        raise ValueError(
            f"Task {task.name!r} has unit {task.unit!r} with no entry in "
            f"UNIT_MEANING. Add one sentence saying what the unit means "
            f"(qadmet/tasks/registry.py) before registering the task."
        )
    TASK_REGISTRY.register(task.name)(task)  # type: ignore[arg-type]
    return task


def register_task_set(ts: TaskSet) -> TaskSet:
    TASK_SETS.register(ts.name)(ts)  # type: ignore[arg-type]
    return ts


def resolve_task_types(task_names: Sequence[str]) -> list[str]:
    """Name list -> type list (raises ValueError if a name is not registered)."""
    return [TASK_REGISTRY.get(t).type for t in task_names]
