"""Multi-seed training loop.

Reorganizes the seed loop of the old ``run_mtl_*`` (scripts-old/pipeline_mtl.py:1502-1839)
around the spec. For each seed: (a) seed_everything (b) model build (c) Trainer.fit
(d) runs test prediction and returns the accumulated ``SeedRun`` results.

This module has no training or prediction logic of its own. It takes external responsibilities as callbacks
(build/train/predict). The actual calls are made by ``qadmet.runners.train``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from qadmet.core.logging import get_logger
from qadmet.core.seed import seed_everything

logger = get_logger("qadmet.training.seed_loop")


@dataclass
class SeedRun:
    """Result bundle of one seed's training."""

    seed: int
    ckpt_path: Path | None
    metrics: dict[str, Any] = field(default_factory=dict)
    val_predictions: Any = None  # Free-form (DataFrame / dict, etc.). Defined by the runner.
    test_predictions: Any = None
    extras: dict[str, Any] = field(default_factory=dict)


def run_seed_loop(
    *,
    seeds: Sequence[int],
    fit_one: Callable[[int, Path], SeedRun],
    ckpt_root: Path,
) -> list[SeedRun]:
    """Call ``fit_one(seed, ckpt_dir)`` for each seed and collect the results.

    Args:
        seeds: List of seeds to train.
        fit_one: Callback responsible for training and prediction of one seed.
            Arguments (seed, seed_ckpt_dir) → returns a ``SeedRun``.
        ckpt_root: Parent of the per-seed checkpoint directories. A ``seed_{N}`` subdirectory is
            created automatically.

    Returns:
        List of ``SeedRun`` (in input order).

    Note:
        ``seed_everything`` is exposed only so that fit_one calls it; several stages besides training
        are affected by the seed, so fit_one decides when to call it.
    """
    runs: list[SeedRun] = []
    ckpt_root.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        seed_dir = ckpt_root / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        seed_everything(seed)
        logger.info("seed start", extra={"payload": {"seed": seed, "ckpt_dir": str(seed_dir)}})
        run = fit_one(seed, seed_dir)
        runs.append(run)
        logger.info(
            "seed done",
            extra={
                "payload": {
                    "seed": seed,
                    "ckpt": str(run.ckpt_path) if run.ckpt_path else None,
                    "metrics": run.metrics,
                }
            },
        )
        # Release memory between seeds: CUDA reserved memory left by the previous seed's model/optimizer
        # is freed to prevent OOM from accumulated fragmentation when building the next seed. Recipes
        # near the GPU ceiling, such as 4-modality, hit OOM at seed 1+ without this (observed).
        _release_between_seeds()
    return runs


def _release_between_seeds() -> None:
    """Free Python GC and the CUDA cache at a seed boundary (when available)."""
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except ImportError:
        pass
