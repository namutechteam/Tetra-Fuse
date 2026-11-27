"""Split utilities. Currently a placeholder, since the TDC scaffold split is used as is."""

from __future__ import annotations


def split_signature(name: str, seeds: tuple[int, ...]) -> str:
    """Deterministic string for stabilizing the recipe lineage hash."""
    return f"{name}::seeds={list(seeds)}"
