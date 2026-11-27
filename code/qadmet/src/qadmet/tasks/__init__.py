"""TDC ADMET task definitions — single source of truth.

Importing ``qadmet.tasks`` automatically initializes ``TASK_REGISTRY`` and ``TASK_SETS``.
Other modules must take task names, metrics, and group information only from this package.
"""

from qadmet.tasks.registry import TASK_REGISTRY, TASK_SETS, Task, TaskSet
from qadmet.tasks import tdc_admet  # noqa: F401  — registers at import time
from qadmet.tasks import pxr  # noqa: F401  — PXR challenge 4-task
from qadmet.tasks import polaris_fang  # noqa: F401  — Polaris ADME-Fang 6-task

__all__ = ["TASK_REGISTRY", "TASK_SETS", "Task", "TaskSet"]
