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
    """(label, recomputed, published, tolerance) for every number in the paper.

    Labels name the revised numbering. Several quantities moved out of a
    numbered table and into a Note or Figure S4 in the revision; the label says
    where each one is printed now, so a failure points at a place in the paper
    rather than at a table that no longer exists.
    """
    panel = P.build()
    k5 = S.k5_frame()
    t2 = T.table2(panel)
    t3 = T.table3(k5)
    design = S.note_design_comparisons()
    accounting = S.note_score_accounting(k5)
    measures = S.note_diversity_measures()["diversity_measures"]
    effects = S.note_design_factor_effects(panel)
    excl = S.note_exclusion_correlations(panel).set_index("population")
    sweep = S.s3().set_index("k")
    u = M.distinctiveness()
    q = pd.Series({m: E.mean_score([m]) for m in E.MODELS})

    # --- Section 2.1 and Table 1
    yield "Tetra-Fuse test norm_score", E.mean_score(E.TETRA_FUSE), 0.854, 5e-4
    yield "all ten models test norm_score", E.mean_score(E.MODELS), 0.837, 5e-4
    yield "Table 1 CheMeleon.STL norm_score", E.mean_score(["stl_chemeleon"]), 0.6331, 5e-5
    yield "Table 1 D-MPNN.STL norm_score", E.mean_score(["stl_dmpnn"]), 0.2098, 5e-5
    yield "Table 1 CheMeleon.STL distinctiveness", u["stl_chemeleon"], 0.236, 5e-4
    yield "Table 1 D-MPNN.STL distinctiveness", u["stl_dmpnn"], 0.318, 5e-4
    yield "Note S3 MAP.STL validation (combined)", (
        E.mean_score(["stl_map"], "val") + E.mean_score(["stl_map"], "val", "seedavg")
    ), 1.4239, 5e-5

    # --- Section 2.3, Figure 4
    yield "Figure 4a base-level quality-distinctiveness r", (
        pearsonr(u.to_numpy(), q.loc[u.index].to_numpy()).statistic), -0.952, 5e-4
    yield "Figure 4b combination-level r", (
        pearsonr(k5.quality, k5.diversity).statistic), -0.908, 5e-4
    for k, want in ((2, -0.732), (3, -0.836), (4, -0.882), (5, -0.908)):
        yield (f"Section 2.3 size-{k} quality-diversity r",
               excl.pearson_r[f"subsets of size {k}"], want, 5e-4)
    yield "Section 2.3 r excluding D-MPNN.STL", (
        excl.pearson_r["base models, D-MPNN.STL excluded"]), -0.83, 5e-3
    yield "Section 2.3 r excluding both D-MPNN variants", (
        excl.pearson_r["base models, both D-MPNN variants excluded"]), -0.85, 5e-3
    yield "Section 2.3 size-5 r excluding D-MPNN.STL", (
        excl.pearson_r["subsets of size 5, D-MPNN.STL excluded"]), -0.72, 5e-3
    # The three values below pin the duplicate-SMILES convention documented in
    # ``measures._cells``: duplicate rows stay separate everywhere. Averaging
    # them first gives 0.231 and 0.315 instead, so either of the first two
    # catches a change of convention. The correlations above cannot do this job
    # -- both conventions round to -0.95.
    yield "Figure S3 Tetra-Fuse diversity", M.diversity(E.TETRA_FUSE), 0.233, 5e-4
    yield "Note S4 D-MPNN.STL prediction uniqueness", u["stl_dmpnn"], 0.318, 5e-4
    yield "Note S4 D-MPNN.STL residual uniqueness", (
        M.distinctiveness(kind="resid")["stl_dmpnn"]), 0.173, 5e-4

    # --- Section 2.4 and Table 2
    yield "Table 2 row 1 quality coef", t2.quality_coef[0], 0.976, 5e-4
    yield "Table 2 row 1 diversity coef", t2.diversity_coef[0], 0.379, 5e-4
    yield "Table 2 row 1 best-member coef", t2.best_member_coef[0], 0.092, 5e-4
    yield "Table 2 row 2 quality coef", t2.quality_coef[1], 1.068, 5e-4
    yield "Table 2 row 2 diversity coef", t2.diversity_coef[1], 0.441, 5e-4
    yield "Table 2 row 3 quality coef", t2.quality_coef[2], 0.922, 5e-4
    yield "Table 2 row 3 diversity coef", t2.diversity_coef[2], 0.596, 5e-4
    yield "Section 2.4 endpoints with a positive diversity coef", (
        float(S.note_endpoint_diversity_coefficients(panel).attrs["n_positive"])
    ), 19.0, 0.5
    yield "Note S4 two-term R^2", S.note_design_factor_fit(panel).r_squared[0], 0.787, 5e-4
    yield "Note S4 augmented R^2", S.note_design_factor_fit(panel).r_squared[1], 0.822, 1e-3
    yield "Note S4 paradigm-mixing coefficient", (
        float(effects.set_index("design_factor").partial_effect["paradigm mixing"])
    ), 0.031, 5e-4
    yield "Note S4 MAP coefficient", (
        float(effects.set_index("design_factor")
              .partial_effect["feature-level fusion (MAP present)"])
    ), -0.004, 5e-4

    # --- Section 2.5 and Table 3
    yield "Table 3 validation base-model r", t3.estimate[0], -0.853, 5e-4
    yield "Table 3 test base-model r", t3.estimate[1], -0.952, 5e-4
    yield "Table 3 validation partial correlation", t3.estimate[2], 0.57, 5e-3
    yield "Table 3 test partial correlation", t3.estimate[3], 0.73, 5e-3
    yield "Table 3 diversity rank agreement", t3.estimate[4], 0.982, 5e-4
    for k, want in ((4, 0.0334), (5, 0.0108), (6, 0.0031)):
        yield (f"Table S3 combined increment at k = {k}",
               sweep.combined_increment[k], want, 5e-5)

    # --- Section 2.6, Figure S4, Table S1
    yield "Section 2.6 Tetra-Fuse minus all ten", (
        E.mean_score(E.TETRA_FUSE) - E.mean_score(E.MODELS)), 0.017, 5e-4
    yield "Figure S4 Tetra-Fuse quality percentile", (
        accounting.quality_percentile[0]), 80.0, 0.5
    yield "Figure S4 Tetra-Fuse diversity percentile", (
        accounting.diversity_percentile[0]), 29.0, 0.5
    yield "Figure S4 Tetra-Fuse mean member quality", (
        accounting.mean_member_quality[0]), 0.562, 5e-4
    yield "Figure S4 optimum test norm_score", accounting.test_norm_score[1], 0.884, 5e-4
    yield "Figure S4 optimum mean member quality", (
        accounting.mean_member_quality[1]), 0.599, 5e-4
    yield "Figure S4 mean of the 252 ensemble score", (
        accounting.test_norm_score[2]), 0.798, 5e-4
    yield "Figure S4 mean subset diversity", accounting.member_diversity[2], 0.248, 5e-4
    yield "Table S1 across-task mean norm_score", (
        S.note_tetra_fuse_leaderboard().norm_score.iloc[-1]), 0.854, 5e-4

    # --- Note S4 alternative diversity measure
    yield "Note S4 primary-measure r", (
        measures.base_level_quality_uniqueness_r[0]), -0.952, 5e-4
    yield "Note S4 residual-measure r (matched)", (
        measures.base_level_quality_uniqueness_r[1]), -0.556, 5e-4
    yield "Note S4 residual-measure r (seed-averaged)", (
        measures.base_level_quality_uniqueness_r[2]), -0.696, 5e-4
    yield "Note S4 rank correlation of the two measures", (
        measures.attrs["rank_correlation_between_measures"]), 0.67, 5e-3

    # --- Table 4 and Table S2
    yield "Table 4 Polaris mean Pearson r", T.table4().attrs["mean_r"], 0.819, 5e-4

    for i, (_, r) in enumerate(design.iterrows(), start=1):
        yield f"Table S2 row {i} delta", r.delta, r.published_delta, 5e-4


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
