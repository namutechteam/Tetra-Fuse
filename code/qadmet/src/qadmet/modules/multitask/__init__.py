"""multitask Lightning module.

Assembles Spec(``BackboneSpec + FusionSpec + HeadSpec + LossSpec``) → ``LightningModule``.
Because ``lightning`` is relatively heavy at import time, this sub-package is not imported
from the ``__init__`` of ``qadmet.modules``. There is no registry to register, so there are
no import-time side effects. Callers import it explicitly::

    from qadmet.modules.multitask import MultitaskLitModule

"""

from __future__ import annotations

from .lit_module import (
    BackboneAdapter,
    MultitaskLitModule,
    register_input_adapter,
)

__all__ = ["MultitaskLitModule", "BackboneAdapter", "register_input_adapter"]
