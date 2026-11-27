"""Fusion modules: combine K modality embeddings into one nn module.

Common forward signature:
    forward(embeddings: list[Tensor (B, D_i)]) -> tuple[Tensor (B, output_dim), Tensor (B, K)]
        - The second return value is alpha (gate weight). Uniform or meaningless fusion also keeps this format.

FUSIONS registry keys:
    - ``concat``      : plain concat → linear projection.
    - ``attention``   : legacy ``AttentionFusion`` (softmax gate).
    - ``gated``       : sigmoid gate — slot for mitigating alpha-collapse.
    - ``robust_attention`` : tau annealing + modality dropout + residual.
    - ``uncertainty_attention`` : robust + learned modality precision (linked to MixedTaskUncertaintyLoss).
    - ``film``        : affine modulation of the primary modality by auxiliary modalities
      (CheMeleon main + MoLFormer/UniMol2/GraphMVP auxiliary pattern).
    - ``group_routed`` : per-group static gate + optional cross-modal self-attn
      enrichment. Removes RGR dynamic routing and moves the per-task routing insight
      from stacking to the fusion stage as GR-MF. Output (B, n_groups, D) → grouped_routed head.
    - ``multi_film`` : K branches, each with one modality as primary and the rest used
      for FiLM modulation → cross-attention late fusion. Symmetric FiLM (weakly symmetric).
    - ``cross_attention`` : asymmetric primary (query) + aux (K/V) cross-attention injection
      (TransformerDecoder, primary chosen by primary_idx). Redesigned after dropping the symmetric multi_film.
"""

from __future__ import annotations

from .registry import FUSIONS  # noqa: F401
from . import concat  # noqa: F401
from . import attention  # noqa: F401
from . import gated  # noqa: F401
from . import robust_attention  # noqa: F401
from . import uncertainty_attention  # noqa: F401
from . import film  # noqa: F401
from . import group_routed  # noqa: F401
from . import multi_film  # noqa: F401
from . import cross_attention  # noqa: F401
from .concat import ConcatFusion
from .attention import AttentionFusion
from .gated import GatedFusion
from .robust_attention import RobustAttentionFusion
from .uncertainty_attention import UncertaintyAttentionFusion
from .film import FilmFusion
from .group_routed import GroupRoutedFusion
from .multi_film import MultiFilmFusion
from .cross_attention import CrossAttentionFusion

__all__ = [
    "FUSIONS",
    "ConcatFusion",
    "AttentionFusion",
    "GatedFusion",
    "RobustAttentionFusion",
    "UncertaintyAttentionFusion",
    "FilmFusion",
    "GroupRoutedFusion",
    "MultiFilmFusion",
    "CrossAttentionFusion",
]
