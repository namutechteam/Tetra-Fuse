"""Training loop builders — Lightning Trainer / Callback / seed loop.

This package takes a ``TrainerSpec`` and builds a lightning ``Trainer`` instance and standard
callbacks. Building the training data and model is the responsibility of ``qadmet.runners.train``.

Lazy import:
    ``lightning`` is imported only inside sub-modules. This ``__init__`` itself
    does not pull in lightning when other parts of ``qadmet`` import it.
"""

from qadmet.training.callbacks import build_callbacks, extract_best_val_loss
from qadmet.training.seed_loop import SeedRun, run_seed_loop
from qadmet.training.trainer import build_trainer

__all__ = [
    "SeedRun",
    "build_callbacks",
    "build_trainer",
    "extract_best_val_loss",
    "run_seed_loop",
]
