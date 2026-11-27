"""Target column transforms (log1p, etc.).

Generalizes the formerly hardcoded ``LOG_TRANSFORM_TASKS`` set to task metadata
(Task.log_transform=True).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def apply_log1p(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    """Return a copy with log1p applied to the given columns."""
    out = df.copy()
    for c in columns:
        if c in out.columns:
            out[c] = np.log1p(out[c])
    return out


def invert_log1p(values: np.ndarray) -> np.ndarray:
    return np.expm1(values)
