"""evaluation: tools for computing and comparing metrics of new artifacts.

Three modules:

- ``tdc_benchmark``: ``predictions.parquet`` -> 7-column metric table, same format as the legacy phase result CSV
  (`load_predictions`, `per_task_metric_df`, `evaluate_artifact`).
  Self-contained and sklearn-based, with no dependency on the TDC internet service.
- ``compare``: merges new artifacts and legacy phase CSVs into a wide pivot and computes the W/L/T
  summary. Used by ``runners.evaluate``.
- ``leaderboard``: scrapes the TDC web leaderboard + cache (optional). Replaces the legacy
  ``compare_leaderboard.py``. requests/bs4 are imported lazily.

Why:
    The parity directory holds one-off regression guards comparing legacy phase results with new artifacts.
    The evaluation package is user-facing: it is called from recipes to create artifacts and
    records comparison results in the lineage graph. ``parity._metrics`` becomes a compatibility wrapper around this module's
    ``tdc_benchmark`` functions, reusing them unchanged.

Note:
    This package does not use the registry, so importing it has no side effects.
    Users call the functions directly in the form
    ``from qadmet.evaluation.tdc_benchmark import evaluate_artifact``.
"""

from qadmet.evaluation.tdc_benchmark import (
    evaluate_artifact,
    load_predictions,
    metric_direction,
    per_task_metric_df,
)

__all__ = [
    "evaluate_artifact",
    "load_predictions",
    "metric_direction",
    "per_task_metric_df",
]
