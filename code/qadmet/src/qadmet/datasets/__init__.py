"""Raw dataset loaders, splitter and transforms.

This package does not depend directly on chemprop objects (kept separate from training code).
The training pipeline in ``qadmet.training`` takes the output of this module (pd.DataFrame)
and converts it to chemprop datapoints.
"""

from qadmet.datasets.registry import DATASETS
from qadmet.datasets import tdc_admet  # noqa: F401  — registers at import time
from qadmet.datasets import pxr_activity  # noqa: F401  — PXR challenge

__all__ = ["DATASETS"]
