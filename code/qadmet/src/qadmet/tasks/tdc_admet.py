"""Register the TDC ADMET 22 tasks and load grouping TaskSets.

Origin: scripts-old/pipeline_mtl.py:52-127.
Do not change task metadata (type/metric/log_transform) or the task list and order;
they are the single source of truth for leaderboard score comparison.

Groupings (which task belongs to which group) are externalized to ``recipes/groupings/*.yaml``,
and :func:`qadmet.tasks.grouping_loader.load_grouping_task_sets` reads and registers them at import time.
The g1/clfreg/pertask comparison groups are derived mechanically from ``ALL_TASKS``, so they stay in code.
"""

from __future__ import annotations

from qadmet.tasks.grouping_loader import load_grouping_task_sets
from qadmet.tasks.registry import Task, TaskSet, register_task, register_task_set

# ---------------------------------------------------------------------------- classification tasks

_CLASSIFICATION = [
    Task("HIA_Hou", "classification", "auroc", unit="probability"),
    Task("Pgp_Broccatelli", "classification", "auroc", unit="probability"),
    Task("Bioavailability_Ma", "classification", "auroc", unit="probability"),
    Task("BBB_Martins", "classification", "auroc", unit="probability"),
    Task("CYP2C9_Veith", "classification", "auprc", unit="probability"),
    Task("CYP2D6_Veith", "classification", "auprc", unit="probability"),
    Task("CYP3A4_Veith", "classification", "auprc", unit="probability"),
    Task("CYP2C9_Substrate_CarbonMangels", "classification", "auprc", unit="probability"),
    Task("CYP2D6_Substrate_CarbonMangels", "classification", "auprc", unit="probability"),
    Task("CYP3A4_Substrate_CarbonMangels", "classification", "auroc", unit="probability"),
    Task("hERG", "classification", "auroc", unit="probability"),
    Task("AMES", "classification", "auroc", unit="probability"),
    Task("DILI", "classification", "auroc", unit="probability"),
]

# ---------------------------------------------------------------------------- regression tasks

_REGRESSION = [
    Task("Caco2_Wang", "regression", "mae", unit="log10(cm/s)"),  # see registry.Task.unit
    Task("Lipophilicity_AstraZeneca", "regression", "mae", unit="log-ratio (logD7.4)"),
    Task("Solubility_AqSolDB", "regression", "mae", unit="log mol/L"),
    Task("PPBR_AZ", "regression", "mae", unit="% bound"),
    # The 4 PK parameters below have heavy-tailed distributions -> log1p transform.
    Task("VDss_Lombardo", "regression", "spearman", log_transform=True, unit="L/kg"),
    Task("Half_Life_Obach", "regression", "spearman", log_transform=True, unit="hr"),
    Task("Clearance_Hepatocyte_AZ", "regression", "spearman", log_transform=True,
         unit="uL/min/10^6 cells"),
    Task("Clearance_Microsome_AZ", "regression", "spearman", log_transform=True,
         unit="mL/min/g"),
    Task("LD50_Zhu", "regression", "mae", unit="log(1/(mol/kg))"),
]

for _t in _CLASSIFICATION + _REGRESSION:
    register_task(_t)


# ---------------------------------------------------------------------------- canonical task list

# Single source of truth for the task list and order. The ``tasks: tdc_admet_22`` key in grouping YAML refers to this order
# so the order stays the same regardless of grouping (checkpoint/leaderboard parity).
ALL_TASKS: tuple[str, ...] = tuple(t.name for t in _CLASSIFICATION + _REGRESSION)

# Canonical task lists that the ``tasks`` field in grouping YAML can reference.
TASK_LISTS: dict[str, tuple[str, ...]] = {
    "tdc_admet_22": ALL_TASKS,
}

# ---------------------------------------------------------------------------- TDC22 + PXR3 = 25-task
# plan_details.md §2.2. The PXR 3 tasks are appended after TDC 22 (fixed order = parity).
# pxr.py depends only on the registry, so there is no circular import. Register before calling grouping_loader
# so that the ``tasks: tdc_pxr_25`` key in grouping YAML resolves.
from qadmet.tasks.pxr import PXR_3  # noqa: E402

TDC_PXR_25: tuple[str, ...] = ALL_TASKS + PXR_3
TASK_LISTS["tdc_pxr_25"] = TDC_PXR_25

# For STL-CheMeleon: all 25 tasks are singleton groups (per-task, no grouping).
register_task_set(
    TaskSet(
        name="tdc_pxr_25_pertask",
        tasks=TDC_PXR_25,
        initial_grouping={t: (t,) for t in TDC_PXR_25},
        notes="TDC22+PXR3 25-task, singleton group per task (STL-CheMeleon, no grouping).",
    )
)


# ---------------------------------------------------------------------------- grouping TaskSet loading
# recipes/groupings/*.yaml → register_task_set:
#   - tdc_admet_22          (empirical 7-group, baseline)
#   - tdc_admet_22_mech     (mechanism-aligned 7-group)
#   - tdc_admet_22_causal6  (causal-chain 6-group)
#   - tdc_admet_5_sanity    (5-task subset for diagnosing 4-modality overfit)
load_grouping_task_sets(TASK_LISTS)


# ---------------------------------------------------------------------------- reference TaskSets for group exploration
# Same task list as tdc_admet_22; only the grouping differs (routing group experiments).
# All use the same 22-task data/evaluation sets, so objectives can be compared directly.
# The 3 below are baselines mechanically derived from ALL_TASKS / task type, so they are generated in code
# instead of externalized to YAML (externalizing would risk duplication and drift with ALL_TASKS).
_CLS_NAMES: tuple[str, ...] = tuple(t.name for t in _CLASSIFICATION)
_REG_NAMES: tuple[str, ...] = tuple(t.name for t in _REGRESSION)

# G=1 — all tasks hard-share (single trunk).
register_task_set(
    TaskSet(
        name="tdc_admet_22_g1",
        tasks=ALL_TASKS,
        initial_grouping={"all": ALL_TASKS},
        notes="TDC ADMET 22-task, single group (full hard-share) — lower-bound comparison for grouping experiments.",
    )
)

# G=2 — classification/regression split.
register_task_set(
    TaskSet(
        name="tdc_admet_22_clfreg",
        tasks=ALL_TASKS,
        initial_grouping={"classification": _CLS_NAMES, "regression": _REG_NAMES},
        notes="TDC ADMET 22-task, clf(13)/reg(9) 2-group — comparison for grouping experiments.",
    )
)

# G=22 — independent trunk per task (no sharing).
register_task_set(
    TaskSet(
        name="tdc_admet_22_pertask",
        tasks=ALL_TASKS,
        initial_grouping={t: (t,) for t in ALL_TASKS},
        notes="TDC ADMET 22-task, singleton group per task (no sharing) — comparison for grouping experiments.",
    )
)
