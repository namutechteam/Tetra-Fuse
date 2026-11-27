"""Regression tests against the published values.

Every entry below is a number that appears in the manuscript or the Supporting
Information. ``run()`` recomputes it and reports the difference, so that a
change to the engine cannot quietly move a published figure. Tolerances are the
rounding width of the published value, not a fudge factor.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from . import contrasts as C
from . import engine as E
from . import measures as M
from . import panel as P
from . import tables as T
from . import tables_si as S


def _checks():
    panel = P.build()
    k5 = S.k5_frame()
    t4 = T.table4(panel)
    s8 = S.s8()
    s12 = S.s12(k5)
    s13 = S.s13()
    u = M.distinctiveness()
    q = pd.Series({m: E.mean_score([m]) for m in E.MODELS})

    yield "Tetra-Fuse test norm_score", E.mean_score(E.TETRA_FUSE), 0.854, 5e-4
    yield "all ten models test norm_score", E.mean_score(E.MODELS), 0.837, 5e-4
    yield "CheMeleon.STL test norm_score", E.mean_score(["stl_chemeleon"]), 0.6331, 5e-5
    yield "D-MPNN.STL test norm_score", E.mean_score(["stl_dmpnn"]), 0.2098, 5e-5
    yield "MAP.STL validation (combined)", (
        E.mean_score(["stl_map"], "val") + E.mean_score(["stl_map"], "val", "seedavg")
    ), 1.4239, 5e-5
    yield "Fig 4a base-level quality-distinctiveness r", (
        pearsonr(u.to_numpy(), q.loc[u.index].to_numpy()).statistic), -0.95, 5e-3
    yield "Fig 4b combination-level r", (
        pearsonr(k5.quality, k5.diversity).statistic), -0.91, 5e-3
    # The three values below pin the duplicate-SMILES convention documented in
    # ``measures._cells``: duplicate rows stay separate everywhere. Averaging
    # them first gives 0.231 and 0.315 instead, so either of the first two
    # catches a change of convention. The correlations above cannot do this job
    # -- both conventions round to -0.95.
    yield "Table S12 Tetra-Fuse diversity", (
        M.diversity(E.TETRA_FUSE)), 0.233, 5e-4
    yield "Table S13 D-MPNN.STL prediction uniqueness", (
        u["stl_dmpnn"]), 0.318, 5e-4
    yield "Table S13 D-MPNN.STL residual uniqueness", (
        M.distinctiveness(kind="resid")["stl_dmpnn"]), 0.173, 5e-4
    yield "Table 4 row 1 quality coef", t4.quality_coef[0], 0.976, 5e-4
    yield "Table 4 row 1 diversity coef", t4.diversity_coef[0], 0.379, 5e-4
    yield "Table 4 row 1 best-member coef", t4.best_member_coef[0], 0.092, 5e-4
    yield "Table 4 row 2 quality coef", t4.quality_coef[1], 1.068, 5e-4
    yield "Table 4 row 3 diversity coef", t4.diversity_coef[2], 0.596, 5e-4
    yield "Table 4 row 4 diversity coef", t4.diversity_coef[3], 0.650, 5e-4
    yield "Table S11(a) two-term R^2", S.s11a(panel).r_squared[0], 0.787, 5e-4
    yield "Table S11(a) augmented R^2", S.s11a(panel).r_squared[1], 0.823, 1e-3
    yield "Table S12 Tetra-Fuse quality percentile", (
        s12.quality_percentile[0]), 80.0, 0.5
    yield "Table S12 Tetra-Fuse diversity percentile", (
        s12.diversity_percentile[0]), 29.0, 0.5
    yield "Table S12 oracle test norm_score", s12.test_norm_score[1], 0.884, 5e-4
    yield "Table S13 primary-measure r", (
        s13["tableS13_measures"].base_level_quality_uniqueness_r[0]), -0.95, 5e-3
    yield "Table S13 residual-measure r (matched)", (
        s13["tableS13_measures"].base_level_quality_uniqueness_r[1]), -0.556, 5e-4
    yield "Table S13 rank correlation of the two measures", (
        s13["tableS13_measures"].attrs["rank_correlation_between_measures"]), 0.67, 5e-3
    yield "Table S14(a) two-term R^2", S.s14a(k5).r_squared[0], 0.927, 5e-4
    yield "Table S14(c) test partial correlation", (
        S.s14c().partial_correlation[1]), 0.73, 5e-3
    yield "Table S9 across-task mean norm_score", (
        S.s9().norm_score.iloc[-1]), 0.854, 5e-4
    yield "Table 3 Polaris mean Pearson r", T.table3().attrs["mean_r"], 0.819, 5e-4

    for i, (_, r) in enumerate(s8.iterrows(), start=1):
        yield f"Table S8 row {i} delta", r.delta, r.published_delta, 5e-4


def run(verbose: bool = True) -> pd.DataFrame:
    rows = []
    for name, got, want, tol in _checks():
        ok = abs(got - want) <= tol
        rows.append({"check": name, "recomputed": got, "published": want,
                     "difference": got - want, "tolerance": tol, "pass": ok})
    out = pd.DataFrame(rows)
    if verbose:
        for _, r in out.iterrows():
            flag = "ok  " if r["pass"] else "FAIL"
            print(f"  [{flag}] {r.check:52s} {r.recomputed:+.4f} vs "
                  f"{r.published:+.4f}  (d = {r.difference:+.4f})")
        n = int(out["pass"].sum())
        print(f"\n  {n}/{len(out)} checks passed")
    return out


if __name__ == "__main__":
    import sys
    sys.exit(0 if bool(run()["pass"].all()) else 1)
