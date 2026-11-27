"""ensembles: PredictionSet / MetaDataset / MetaLearner / Calibrator pipeline.

The six stacking strategies from the legacy ``scripts-old/run_stacking_v{1..6}.py`` are unified as ``MetaLearner``
subclasses, and the ``predictions.parquet`` (long format) produced by the ``train`` runner
is reinterpreted through the single ``PredictionSet`` entry point.

Importing the package alone populates ``STRATEGIES`` (the strategies module decorators trigger registration).
"""

from qadmet.ensembles.registry import (
    CALIBRATORS,
    META_MODELS,
    STRATEGIES,
)
from qadmet.ensembles import strategies as _strategies  # noqa: F401  — strategy registration trigger
from qadmet.ensembles import calibrators as _calibrators  # noqa: F401  — calibrator registration trigger
from qadmet.ensembles import meta_models as _meta_models  # noqa: F401  — meta_model registration trigger

__all__ = [
    "STRATEGIES",
    "META_MODELS",
    "CALIBRATORS",
]
