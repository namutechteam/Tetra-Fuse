"""``MetaDataset`` — wide table combining several ``PredictionSet`` objects on the (seed, task, smiles) key.

The standard input format consumed by ``MetaLearner``. The legacy ``run_stacking_v*.py`` zipped per-base dicts
directly; this pattern is unified into an explicit wide DataFrame with (seed, task) grouping.

Schema (wide):
    [seed, task, smiles, y_true, y_pred__<base1>, y_pred__<base2>, ...]

    - join key: (seed, task, smiles, __row_in_group). The same SMILES appearing in the same
      (seed, task, split) more than once in TDC datasets (such as PPBR_AZ, where the same
      molecule has several measurements) is matched by row order using a ``cumcount``-based
      sub-key included in the inner join. This assumes the base models' row order matches
      (same fold loader, same input order).
    - y_true is taken from the first base. A mismatch with another base raises ValueError (classification 0/1
      values must be identical across bases).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
from typing import Iterator

import numpy as np
import pandas as pd

from qadmet.ensembles.prediction_set import PredictionSet


def _y_pred_col(base_name: str) -> str:
    return f"y_pred__{base_name}"


@dataclass
class MetaDataset:
    """Wide-join result of multiple bases.

    Attributes:
        bases: Tuple of base names that determines column order (input order preserved).
        df: Wide DataFrame (schema above).
        split: "test" | "val" — records which split was used for the join.
    """

    bases: tuple[str, ...]
    df: pd.DataFrame
    split: str

    # ------------------------------------------------------------------ factory
    @classmethod
    def from_predictionsets(
        cls,
        predictionsets: list[PredictionSet] | tuple[PredictionSet, ...],
        *,
        split: str = "test",
        check_y_true: bool = True,
    ) -> "MetaDataset":
        """Combine the PredictionSets of K bases with an inner join.

        Args:
            predictionsets: Bases to combine. All names must be unique.
            split: Split to use ("test" or "val").
            check_y_true: If True, verify that y_true agrees across bases (classification 0/1, etc.).

        Returns:
            MetaDataset.

        Raises:
            ValueError: duplicate base name / empty input / y_true mismatch / all bases empty
                so the join result has 0 rows.
        """
        if not predictionsets:
            raise ValueError("predictionsets is empty.")
        names: list[str] = []
        per_base: list[pd.DataFrame] = []
        for ps in predictionsets:
            if ps.name in names:
                raise ValueError(f"Duplicate base name: {ps.name}")
            names.append(ps.name)
            sub = ps.select(split=split)
            if sub.empty:
                raise ValueError(
                    f"PredictionSet {ps.name!r} has no data for split={split!r}."
                )
            # Sub-key for matching repeated SMILES (e.g. PPBR_AZ) by row order.
            sub = sub.assign(
                __row_in_group=sub.groupby(["seed", "task", "smiles"]).cumcount()
            )
            per_base.append(
                sub.rename(columns={"y_pred": _y_pred_col(ps.name)})[
                    ["seed", "task", "smiles", "__row_in_group", "y_true", _y_pred_col(ps.name)]
                ]
            )

        # Inner-join successively, starting from the first base.
        keys = ["seed", "task", "smiles", "__row_in_group"]
        first = per_base[0]
        merged = first.copy()
        for other_name, other in zip(names[1:], per_base[1:]):
            other_renamed = other.rename(columns={"y_true": f"y_true__{other_name}"})
            merged = merged.merge(other_renamed, on=keys, how="inner")
            if check_y_true:
                col = f"y_true__{other_name}"
                # NaN pairs also count as a match (missing targets are normal in regression).
                eq = (
                    merged["y_true"].eq(merged[col])
                    | (merged["y_true"].isna() & merged[col].isna())
                )
                if not eq.all():
                    bad = (~eq).sum()
                    raise ValueError(
                        f"base {other_name!r} y_true disagrees with the reference in {bad} rows."
                    )
                merged = merged.drop(columns=[col])

        if merged.empty:
            raise ValueError(
                "The (seed, task, smiles) inner join is empty for all bases."
            )

        # Normalize column order.
        cols = ["seed", "task", "smiles", "y_true", *[_y_pred_col(n) for n in names]]
        merged = merged[cols].reset_index(drop=True)
        return cls(bases=tuple(names), df=merged, split=split)

    # ----------------------------------------------------------------- accessors
    @property
    def y_pred_columns(self) -> list[str]:
        return [_y_pred_col(b) for b in self.bases]

    def predictions_matrix(self, sub_df: pd.DataFrame | None = None) -> np.ndarray:
        """Return the base prediction matrix ``(N, K)`` for the selected rows.

        Args:
            sub_df: Subset. If None, the full ``self.df``.
        """
        df = self.df if sub_df is None else sub_df
        return df[self.y_pred_columns].to_numpy(dtype=np.float64)

    def y_true(self, sub_df: pd.DataFrame | None = None) -> np.ndarray:
        df = self.df if sub_df is None else sub_df
        return df["y_true"].to_numpy(dtype=np.float64)

    def iter_tasks(self) -> Iterator[tuple[str, pd.DataFrame]]:
        """Yield groups per ``(task, task_df)`` (in task-sorted order)."""
        for task in sorted(self.df["task"].unique()):
            yield task, self.df[self.df["task"] == task].reset_index(drop=True)

    def iter_seeds(self) -> Iterator[tuple[int, pd.DataFrame]]:
        for seed in sorted(self.df["seed"].unique()):
            yield int(seed), self.df[self.df["seed"] == seed].reset_index(drop=True)
