"""runner modules. Importing registers them in ``RUNNER_REGISTRY`` automatically."""

from qadmet.runners import evaluate as _evaluate  # noqa: F401
from qadmet.runners import precompute as _precompute  # noqa: F401
from qadmet.runners import stack as _stack  # noqa: F401
from qadmet.runners import train as _train  # noqa: F401
# train_stl is imported by train.py at dispatch time (registered under the single "train" key in train.py).

__all__ = ["_evaluate", "_precompute", "_stack", "_train"]
