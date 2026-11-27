"""Binary missing-mask builder for molecules where GFN2-xTB failed.

For molecules where the xtb builder failed (ETKDG 3D embedding failure, xtb SCF divergence,
timeout, etc.), all four channels (dipole/homo_lumo_gap/electrons/total_energy) in the xtb
parquet are NaN. This builder exposes that NaN pattern directly as a 4-dim binary mask: 1.0 means
the corresponding xtb channel is missing. Per molecule, all 4 channels are usually either all 1 or
all 0, but they are kept per channel to handle partial-failure cases.

Why:
    The former phase1.3b (D-MPNN + RDKit2D + xTB) trained with xtb-failed molecules filled with zeros,
    so the model never learned the fact that "xtb failed, hence zero". Concatenating this mask
    alongside the descriptor axis lets the backbone receive the explicit signal that "the xtb
    information for this molecule is unreliable" (a variant of the former missing_policy="mask_token").

Data dependency:
    The xtb parquet must be precomputed first. The default location is
    ``{QADMET_DATA_DIR}/embeddings/xtb.parquet`` (= ``data/embeddings/xtb.parquet``).
    Another location can be set by overriding the ``xtb_parquet_path`` kwarg when instantiating the builder
    (for tests or non-standard layouts).

Note:
    The precompute runner instantiates the builder as ``FEATURE_BUILDERS.get(name)()`` (no kwargs),
    so the default path is resolved lazily in ``__init__`` (the path is not checked at module import
    time; only registry registration happens).
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from qadmet.features.registry import FEATURE_BUILDERS
from qadmet.precompute.base import PrecomputeBase

# Output columns of the xtb builder; the channel order of this mask matches them.
XTB_DESCRIPTOR_COLS: tuple[str, ...] = (
    "dipole",
    "homo_lumo_gap",
    "electrons",
    "total_energy",
)
MASK_COLUMNS: tuple[str, ...] = (
    "gfn_miss_dipole",
    "gfn_miss_gap",
    "gfn_miss_electrons",
    "gfn_miss_total_energy",
)


@FEATURE_BUILDERS.register("gfn_missing_vector")
class GfnMissingVectorBuilder(PrecomputeBase):
    """4-dim mask builder that exposes NaN status of the 4 xtb channels as 0/1 floats.

    Args:
        xtb_parquet_path: Parquet output of the xtb builder. If None, uses
            ``{QADMET_DATA_DIR}/embeddings/xtb.parquet``, the standard precompute location.

    Example:
        >>> builder = GfnMissingVectorBuilder()
        >>> result = builder.compute_batch(["CCO", "FAILED_SMI"])
        >>> result["FAILED_SMI"]  # all 1 (missing) if not in xtb.
        array([1., 1., 1., 1.], dtype=float32)
    """

    name = "gfn_missing_vector"
    column_prefix = ""  # unused; columns are specified directly.
    output_dim = len(MASK_COLUMNS)
    default_batch_size = 4096
    default_checkpoint_every = 50000

    def __init__(self, xtb_parquet_path: Path | str | None = None) -> None:
        if xtb_parquet_path is None:
            import os

            env = os.environ.get("QADMET_XTB_PARQUET")
            if env:
                xtb_parquet_path = env
            else:
                from qadmet.core import paths

                xtb_parquet_path = paths.data_dir() / "embeddings" / "xtb.parquet"
        self.xtb_parquet_path = Path(xtb_parquet_path)

    @property
    def columns(self) -> list[str]:
        return list(MASK_COLUMNS)

    def compute_batch(self, smiles: Sequence[str]) -> dict[str, np.ndarray]:
        """SMILES batch → {smi: 4-dim 0/1 float vector}.

        In the ParquetStore.lookup result, NaN → 1.0 (missing) and finite → 0.0.
        If the SMILES itself is absent from the xtb parquet, NaN is returned and it becomes 1.0 automatically.
        """
        from qadmet.features.stores import ParquetStore

        if not self.xtb_parquet_path.exists():
            raise FileNotFoundError(
                f"xtb parquet missing: {self.xtb_parquet_path}\n"
                f"  First precompute xtb with ``qadmet precompute --recipe recipes/precompute/xtb.yaml``."
            )
        store = ParquetStore(self.xtb_parquet_path)
        arr = store.lookup(list(smiles), list(XTB_DESCRIPTOR_COLS))  # (N, 4) float64.
        mask = np.isnan(arr).astype(np.float32)
        out: dict[str, np.ndarray] = {}
        for i, smi in enumerate(smiles):
            out[smi] = mask[i].copy()
        return out
