"""nn module package: backbones / fusion / heads / losses / multitask.

Import-time registry registration modules are added as Step 3 progresses. Each
sub-package ``__init__`` handles its own registration trigger, so this ``__init__``
only performs lightweight re-exports (avoids heavy imports).
"""

from . import losses  # noqa: F401  — registers LOSSES / PER_TASK_LOSSES
from . import heads  # noqa: F401  — registers HEADS
from . import fusion  # noqa: F401  — registers FUSIONS
from . import backbones  # noqa: F401  — registers BACKBONES (heavy deps lazy)
