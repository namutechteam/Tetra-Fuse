"""Each modality builder module registers itself in ``FEATURE_BUILDERS`` at import time.

Importing this package registers all 7 builders (rdkit2d / xtb / gfn_missing_vector / molformer
/ molformer_tokens / unimol2 / unimol2_lmdb). Heavy dependencies
(descriptastorus / xtb binary / transformers / unimol_v2) are imported only inside builder
methods, so import-time cost stays low.
"""

from qadmet.features.builders import (  # noqa: F401  — registers at import time
    chemeleon_frozen,
    gfn_missing_vector,
    graphmvp_frozen,
    molformer,
    molformer_tokens,
    rdkit2d,
    unimol2,
    unimol2_lmdb,
    xtb,
)
