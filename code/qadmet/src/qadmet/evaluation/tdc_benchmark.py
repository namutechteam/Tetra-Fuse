"""Build, from a new artifact's ``predictions.parquet``, the same
``[dataset, metric, mean, std, ensemble_mean, ensemble_median, n_seeds, n_test]``
table as the legacy phase result CSV.

The legacy ``pipeline_mtl.py:1800-1900`` built this CSV with ``tdc.benchmark_group.admet_group.evaluate_many``
plus prediction-level ensemble (mean/median). This module produces the same layout from a single
long-format parquet. It is self-contained and has no TDC internet dependency, for
reproducibility.

- ``mean`` / ``std`` = mean and standard deviation of the per-seed metric (sklearn metric)
- ``ensemble_mean`` / ``ensemble_median`` = metric computed after averaging/taking the median of predictions across seeds
  (legacy "Step 1 new" prediction-level ensemble)
- ``n_seeds`` / ``n_test`` = diagnostics (number of seeds, number of test rows shared by all seeds)

NaN masking, sigmoid, etc. are already applied by the new train/stack runners (classification
is probabilities, regression is unscaled original units). This module applies no further transformation.

History:
    Lived in ``parity._metrics`` at Step 3.7; moved here at Step 5, when the evaluation
    runner began using the same functions. ``parity._metrics`` is now
    a compatibility shim that re-exports this module's functions.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from qadmet.tasks.metrics import compute_metric
from qadmet.tasks.registry import TASK_REGISTRY, TASK_SETS

if TYPE_CHECKING:  # pragma: no cover
    from qadmet.core.artifacts import ArtifactStore


REQUIRED_COLUMNS = {"seed", "task", "split", "smiles", "y_true", "y_pred"}


def load_predictions(parquet_path: Path, *, split: str = "test") -> pd.DataFrame:
    """Load ``predictions.parquet``, filter by split, and validate required columns."""
    df = pd.read_parquet(parquet_path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"predictions.parquet is missing required columns: {sorted(missing)} — got {list(df.columns)}"
        )
    sub = df[df["split"] == split].copy()
    if sub.empty:
        raise ValueError(f"no rows for split={split!r} (available splits: {sorted(df['split'].unique())})")
    return sub


def _resolve_tasks(predictions: pd.DataFrame, task_set: str | None) -> list[str]:
    """Determine the list of tasks to compare.

    If task_set is given, the ``TASK_SETS`` order is used as is; otherwise the tasks in the parquet
    that are registered in ``TASK_REGISTRY`` are sorted and used.
    """
    if task_set is not None:
        ts = TASK_SETS.get(task_set)
        return list(ts.tasks)
    seen = sorted(predictions["task"].unique())
    return [t for t in seen if t in TASK_REGISTRY._items]  # type: ignore[attr-defined]


def _same_label(a: float, b: float) -> bool:
    """Whether two y_true values agree, counting NaN as equal to NaN.

    Polaris hides its test labels, so y_true is NaN on every one of its test rows; a
    plain ``==`` would report each of them as a disagreement between seeds.
    """
    if np.isnan(a) and np.isnan(b):
        return True
    return bool(a == b)


def per_task_metric_df(
    predictions: pd.DataFrame,
    *,
    task_set: str | None = None,
) -> pd.DataFrame:
    """Per-seed metric mean/standard deviation plus the prediction-level ensemble metric.

    Args:
        predictions: one split of ``predictions.parquet`` (output of load_predictions).
        task_set: ``TASK_SETS`` key (e.g. "tdc_admet_22"). If None, tasks are taken from the parquet.

    Returns:
        ``[dataset, metric, mean, std, ensemble_mean, ensemble_median, n_seeds, n_test]``
        — column layout matches the legacy phase result CSV (plus two diagnostic columns).

    Note:
        Every test row is scored. ``rid`` -- the repeat index of a SMILES within one seed --
        is part of the row key, so a molecule measured more than once contributes each of
        its labels instead of one of them. The prediction-level ensemble is averaged over
        the rows shared by all seeds, and ``n_test`` reports how many that is.
    """
    rows: list[dict] = []
    tasks = _resolve_tasks(predictions, task_set)

    for task_name in tasks:
        meta = TASK_REGISTRY.get(task_name)
        metric = meta.metric
        sub = predictions[predictions["task"] == task_name]
        if sub.empty:
            rows.append({
                "dataset": task_name, "metric": metric,
                "mean": float("nan"), "std": float("nan"),
                "ensemble_mean": float("nan"), "ensemble_median": float("nan"),
                "n_seeds": 0, "n_test": 0,
            })
            continue

        seed_ids = sorted(sub["seed"].unique())
        per_seed_score: list[float] = []
        # One entry per test row, keyed by (smiles, rid).
        #
        # ``rid`` numbers the repeats of a SMILES inside a single seed, which keeps every
        # test row instead of collapsing a molecule to one of its measurements. PPBR_AZ is
        # the case that forces this: its 559 test rows hold only 343 distinct SMILES,
        # because the AZ assay was run in five species, and those repeats carry *different*
        # labels. Deduplicating scored 343 rows against one arbitrarily chosen species and
        # made the number depend on row order, so it matched neither the TDC leaderboard nor
        # the published tables. Same row key as repro/engine.py, so the scoring paths agree.
        y_true_by_row: dict[tuple[str, int], float] = {}
        seed_pred_by_row: dict[int, dict[tuple[str, int], float]] = {s: {} for s in seed_ids}

        for s in seed_ids:
            seed_sub = sub[sub["seed"] == s]
            # cumcount numbers rows in the order they appear, so rid pairs a repeat with
            # the same repeat in every other seed only as long as the prediction writer
            # emits test rows in a fixed order. The y_true guard below is what notices
            # when it does not.
            rids = seed_sub.groupby("smiles").cumcount()
            yt = seed_sub["y_true"].to_numpy()
            yp = seed_sub["y_pred"].to_numpy()
            score = compute_metric(metric, yt, yp)
            if np.isfinite(score):
                per_seed_score.append(float(score))
            for key, t, p in zip(zip(seed_sub["smiles"], rids), yt, yp):
                first = y_true_by_row.setdefault(key, float(t))
                if not _same_label(first, float(t)):
                    raise ValueError(
                        f"task {task_name!r}: test row {key!r} carries y_true {first} on an "
                        f"earlier seed but {float(t)} on seed {s}. The seeds disagree on row "
                        f"order, so averaging their predictions would mix different "
                        f"measurements. Fix the prediction writer, not this scorer."
                    )
                seed_pred_by_row[s][key] = float(p)

        # Ensemble only the test rows shared by all seeds.
        common = sorted(set.intersection(*(set(d) for d in seed_pred_by_row.values()))) \
            if seed_pred_by_row else []
        if common:
            stack = np.stack([
                np.array([seed_pred_by_row[s][k] for k in common], dtype=np.float64)
                for s in seed_ids
            ])
            yt_common = np.array([y_true_by_row[k] for k in common], dtype=np.float64)
            ens_mean = compute_metric(metric, yt_common, stack.mean(axis=0))
            ens_med = compute_metric(metric, yt_common, np.median(stack, axis=0))
        else:
            ens_mean = float("nan")
            ens_med = float("nan")

        if per_seed_score:
            mean_v = float(np.mean(per_seed_score))
            std_v = float(np.std(per_seed_score, ddof=0))
        else:
            mean_v = float("nan")
            std_v = float("nan")

        rows.append({
            "dataset": task_name,
            "metric": metric,
            "mean": mean_v,
            "std": std_v,
            "ensemble_mean": float(ens_mean) if np.isfinite(ens_mean) else float("nan"),
            "ensemble_median": float(ens_med) if np.isfinite(ens_med) else float("nan"),
            "n_seeds": len(seed_ids),
            "n_test": len(common),
        })

    return pd.DataFrame(rows)


def metric_direction(metric: str) -> int:
    """+1 = higher is better, -1 = lower is better. Unregistered metrics default to +1."""
    return -1 if metric.lower() == "mae" else +1


def evaluate_artifact(
    name: str,
    *,
    kind: str = "train",
    store: "ArtifactStore | None" = None,
    run_id: str | None = None,
    split: str = "test",
    task_set: str | None = None,
) -> pd.DataFrame:
    """Artifact's ``predictions.parquet`` -> 7-column metric DataFrame.

    Works for any kind (train / stack / predict) as long as ``predictions.parquet`` exists.

    Args:
        name: artifact name (recipe ``name``).
        kind: artifact kind (``"train"`` | ``"stack"`` | ``"predict"``, etc.).
        store: ArtifactStore. If not given, the default store is used.
        run_id: if given, that run; otherwise the latest.
        split: value of the split column in ``predictions.parquet`` (usually ``"test"``).
        task_set: task bundle to compare (``TASK_SETS`` key). If None, the tasks present in the parquet.

    Returns:
        per_task_metric_df result as a DataFrame.

    Raises:
        FileNotFoundError: artifact or ``predictions.parquet`` not found.
        ValueError: no rows for the split, or required columns missing.
    """
    from qadmet.core.artifacts import ArtifactStore

    if store is None:
        store = ArtifactStore()
    if run_id is not None:
        artifact = store.load(kind, name, run_id)
    else:
        artifact = store.latest(kind, name)
        if artifact is None:
            raise FileNotFoundError(f"artifact not found: {kind}/{name}")
    parquet = artifact.data_dir / "predictions.parquet"
    if not parquet.exists():
        raise FileNotFoundError(f"predictions.parquet not found: {parquet}")
    preds = load_predictions(parquet, split=split)
    return per_task_metric_df(preds, task_set=task_set)
