"""MissingPolicy: missing-value handling strategies per modality.

Exposes the CLAUDE.md improvement (graceful handling of molecules whose UniMol2 3D conversion fails)
as a formal API. The former code scattered ``np.nan_to_num(..., nan=0.0)`` and separate
mask channels across the code.

Strategies:
- ``zero``: replace NaN with 0 (former default behavior).
- ``mask_token``: replace NaN with 0 and concatenate a separate mask channel. The model
  learns missingness by referring to the mask channel.
- ``drop_row``: drop rows containing any NaN (for training; unsuitable for inference).
"""

from __future__ import annotations

from typing import Protocol, Tuple

import numpy as np

from qadmet.core.registry import Registry


class MissingPolicy(Protocol):
    """Strategy interface: array → (cleaned_array, mask_array_or_None)."""

    def __call__(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray | None]: ...


MISSING_POLICIES: Registry[MissingPolicy] = Registry("missing_policies")


@MISSING_POLICIES.register("zero")
def _zero(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray | None]:
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32), None


@MISSING_POLICIES.register("mask_token")
def _mask_token(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray | None]:
    """Return the per-channel 0/1 missing mask alongside the cleaned array.

    Note:
        The caller uses the returned mask, e.g. via ``np.concatenate([cleaned, mask], axis=1)``.
        This grows the model input dimension, so it must be reflected when computing the BackboneSpec input dim.
    """
    mask = np.isnan(x).astype(np.float32)
    cleaned = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return cleaned, mask


@MISSING_POLICIES.register("drop_row")
def _drop_row(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray | None]:
    keep = ~np.isnan(x).any(axis=1)
    return x[keep].astype(np.float32), keep.astype(bool)


def apply_policy(name: str, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray | None]:
    """Convenience function: registry lookup and application."""
    return MISSING_POLICIES.get(name)(x)
