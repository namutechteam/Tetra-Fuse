"""FeatureBuilderRegistry: registers the feature calculator for each modality.

Each builder only needs to satisfy the ``compute(smiles_list) -> dict[str, np.ndarray]`` interface.
Concrete builders live in ``qadmet.features.builders.*``.
"""

from __future__ import annotations

from qadmet.core.registry import Registry

FEATURE_BUILDERS: Registry = Registry("feature_builders")
