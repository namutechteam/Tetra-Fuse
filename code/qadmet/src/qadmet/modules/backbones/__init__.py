"""nn backbone package — import trigger for BACKBONES registration.

Heavy dependencies of each backbone (chemprop / transformers+peft / vendored unimol_v2)
are imported lazily inside the class ``__init__``, not at package import time. Importing
this package alone therefore does not load chemprop/transformers/peft.
"""

from __future__ import annotations

from .registry import BACKBONES  # noqa: F401
from . import dmpnn  # noqa: F401  — registers DMPNNBackbone
from . import chemeleon  # noqa: F401  — registers CheMeleonBackbone
from . import molformer_lora  # noqa: F401  — registers MoLFormerLoRABackbone
from . import unimol2_lora  # noqa: F401  — registers UniMol2LoRABackbone
from . import graphmvp  # noqa: F401  — registers GraphMVPBackbone
from . import mlp_embedding  # noqa: F401  — registers MLPEmbeddingBackbone
from .dmpnn import DMPNNBackbone
from .chemeleon import CheMeleonBackbone
from .molformer_lora import MoLFormerLoRABackbone
from .unimol2_lora import UniMol2LoRABackbone
from .graphmvp import GraphMVPBackbone
from .mlp_embedding import MLPEmbeddingBackbone

__all__ = [
    "BACKBONES",
    "DMPNNBackbone",
    "CheMeleonBackbone",
    "MoLFormerLoRABackbone",
    "UniMol2LoRABackbone",
    "GraphMVPBackbone",
    "MLPEmbeddingBackbone",
]
