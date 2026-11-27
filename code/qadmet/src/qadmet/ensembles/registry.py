"""Registry instances for the ensembles domain.

Three kinds:
    - ``STRATEGIES``: ``MetaLearner`` subclass registrations (legacy stacking v1~v6).
    - ``META_MODELS``: scikit-learn-style estimator wrappers (XGBoost / Ridge / LogReg).
    - ``CALIBRATORS``: Platt / isotonic calibrators (optional, used by v6 hybrid and others).

Each registry is looked up by the ``EnsembleSpec.strategy / meta_model / calibrator`` string.
"""

from __future__ import annotations

from qadmet.core.registry import Registry

STRATEGIES: Registry = Registry("strategies")
META_MODELS: Registry = Registry("meta_models")
CALIBRATORS: Registry = Registry("calibrators")

__all__ = ["STRATEGIES", "META_MODELS", "CALIBRATORS"]
