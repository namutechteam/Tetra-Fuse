"""Main-text Tables 1-4.

Numbering follows the revised manuscript and differs from the earlier draft, so
the mapping is recorded here rather than left to be inferred from the contents:

    Table 1  ten candidate models          <- earlier Table 2, plus a
                                             prediction-distinctiveness column
    Table 2  regression specifications     <- earlier Table 4, without its
                                             fourth (k >= 3) row
    Table 3  validation versus test        <- new in the revision
    Table 4  Polaris external evaluation   <- earlier Table 3

The earlier Table 1, a positioning summary of prior work, was dropped in the
revision. Its asset is kept under ``tables/notes_si/`` instead of deleted, so
the claim it recorded can still be traced.

Columns hold numbers at full precision rather than the manuscript's formatted
strings. A reproduction package is read by programs as well as by people, and
"+0.976 (0.737 to 1.215)" cannot be compared numerically; rounding to the
published digits is the reader's step, not this module's.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from . import engine as E
from . import measures as M
from . import panel as P

ASSETS = Path(__file__).resolve().parent / "assets"
POLARIS = E.ROOT / "data" / "polaris_external"


# --- Table 1 -----------------------------------------------------------------

def per_task_wins(split: str = "test") -> pd.Series:
    """How many of the 21 tasks each base model wins on the original metric.

    Ranking on the raw metric rather than on norm_score matters: norm_score is
    a coarse rank statistic and produces many ties, so the column would not sum
    to 21. Ties on the raw metric are broken by giving each tied model an equal
    share, which keeps the total at 21.
    """
    wins = pd.Series(0.0, index=E.MODELS)
    for task in E.tasks():
        raw = {m: E.raw_matched([m], task, split) for m in E.MODELS}
        best = max(raw.values()) if E.higher_is_better(task) else min(raw.values())
        tied = [m for m, v in raw.items() if v == best]
        for m in tied:
            wins[m] += 1.0 / len(tied)
    return wins


def table1(split: str = "test", track: str = "matched") -> pd.DataFrame:
    """Ten candidate models: score, distinctiveness, wins, and encoder passes.

    The distinctiveness column is what makes this table the entry point for the
    quality-diversity argument: the two leftmost numeric columns already move in
    opposite directions, and Figure 4a is their scatter plot.
    """
    wins = per_task_wins(split)
    dist = M.distinctiveness(split=split)
    rows = [{
        "base_model": E.LABEL[m],
        "norm_score": E.mean_score([m], split, track),
        "prediction_distinctiveness": float(dist[m]),
        "per_task_wins": wins[m],
        "encoder_forward_passes": E.PASSES[m],
    } for m in E.MODELS]
    out = pd.DataFrame(rows).sort_values("norm_score", ascending=False,
                                         ignore_index=True)
    assert abs(out.per_task_wins.sum() - len(E.tasks())) < 1e-9, "wins must sum to 21"
    return out


# --- Table 2 -----------------------------------------------------------------

#: The three specifications of Table 2, in the order the manuscript prints them.
#: A fourth specification ("D-MPNN.STL excluded, k >= 3") was reported in the
#: earlier draft and dropped in the revision; it is still computed for
#: ``tables/notes_si/`` by :func:`regression_specifications_all`.
TABLE2_ROWS = (
    ("Primary specification", P.SPEC_MAIN, None, "included"),
    ("Best-member quality omitted", P.SPEC_TWO, None, "omitted"),
    ("D-MPNN·STL-containing subsets excluded", P.SPEC_MAIN,
     "no_dmpnn_stl", "included"),
)

#: Specifications kept for the Notes but no longer printed as a table row.
EXTRA_SPEC_ROWS = (
    ("D-MPNN·STL excluded, k >= 3", P.SPEC_MAIN, "no_dmpnn_stl_k3",
     "included"),
)


def _subsample(panel: pd.DataFrame, which: str | None) -> pd.DataFrame:
    if which is None:
        return panel
    out = panel[panel.has_dmpnn_stl == 0]
    if which == "no_dmpnn_stl_k3":
        out = out[out.k >= 3]
    return out


def _fit_rows(panel: pd.DataFrame, specs) -> pd.DataFrame:
    rows = []
    for label, spec, sub, adjustment in specs:
        d = _subsample(panel, sub)
        fit = P.fit(spec, d)
        ci = fit.conf_int()
        row = {"analysis": label,
               "n_subsets": d.combo.nunique(),
               "best_member_adjustment": adjustment,
               "n_obs": int(fit.nobs),
               "r_squared": fit.rsquared}
        for term, name in (("quality", "quality"), ("diversity", "diversity"),
                           ("best", "best_member")):
            if term in fit.params.index:
                row[f"{name}_coef"] = fit.params[term]
                row[f"{name}_ci_low"] = ci.loc[term, 0]
                row[f"{name}_ci_high"] = ci.loc[term, 1]
                row[f"{name}_p"] = fit.pvalues[term]
        row["quality_ci_includes_1"] = bool(
            row["quality_ci_low"] <= 1.0 <= row["quality_ci_high"])
        rows.append(row)
    return pd.DataFrame(rows)


def table2(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Conditional associations of quality and diversity with ensemble score.

    The quality coefficient is expected to bracket 1: the ensemble score is an
    average of member predictions, so a one-unit lift in mean member quality
    should move the ensemble by about one unit. The best-member coefficient is
    expected to bracket 0: if it did not, the ensemble would be tracking its
    best member rather than its average one.
    """
    panel = P.build() if panel is None else panel
    return _fit_rows(panel, TABLE2_ROWS)


def regression_specifications_all(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Table 2 plus the specifications the revision stopped printing."""
    panel = P.build() if panel is None else panel
    return _fit_rows(panel, TABLE2_ROWS + EXTRA_SPEC_ROWS)


# --- Table 3 -----------------------------------------------------------------

def _partial(score, div, qual) -> float:
    """Correlation of score and diversity after both are linearly detrended on quality."""
    res_s = score - np.polyval(np.polyfit(qual, score, 1), qual)
    res_d = div - np.polyval(np.polyfit(qual, div, 1), qual)
    return float(pearsonr(res_s, res_d).statistic)


def table3(k5: pd.DataFrame | None = None) -> pd.DataFrame:
    """Quality-diversity relationships measured on validation and on test.

    This is the table that makes the selection procedure defensible: every row
    is computed from predictions that already exist, so the relationship can be
    characterised for a trained pool without retraining anything. The estimate
    column is deliberately mixed (Pearson r, partial correlation, Spearman rho)
    because the manuscript row set is mixed; ``statistic`` says which is which.
    """
    if k5 is None:
        from . import tables_si as S
        k5 = S.k5_frame()

    rows = []
    for split, label in (("val", "validation"), ("test", "test")):
        u = M.distinctiveness(split=split)
        q = pd.Series({m: E.mean_score([m], split, "matched") for m in E.MODELS})
        r = float(pearsonr(u.to_numpy(), q.loc[u.index].to_numpy()).statistic)
        lo, hi = M.fisher_ci(r, len(E.MODELS))
        rows.append({
            "relationship": "Base-model quality versus distinctiveness",
            "prediction_data": label,
            "analysis_unit": f"{len(E.MODELS)} models",
            "statistic": "Pearson r",
            "estimate": r, "ci_low": lo, "ci_high": hi,
        })

    for score, div, qual, label in (("val", "diversity_val", "quality_val", "validation"),
                                    ("test", "diversity", "quality", "test")):
        rows.append({
            "relationship": "Ensemble score versus diversity, conditional on "
                            "mean member quality",
            "prediction_data": label,
            "analysis_unit": f"{len(k5)} subsets",
            "statistic": "Partial correlation",
            "estimate": _partial(k5[score].to_numpy(), k5[div].to_numpy(),
                                 k5[qual].to_numpy()),
            "ci_low": np.nan, "ci_high": np.nan,
        })

    rows.append({
        "relationship": "Agreement of within-subset diversity rankings",
        "prediction_data": "validation versus test",
        "analysis_unit": f"{len(k5)} subsets",
        "statistic": "Spearman rho",
        "estimate": float(spearmanr(k5.diversity_val, k5.diversity).statistic),
        "ci_low": np.nan, "ci_high": np.nan,
    })
    return pd.DataFrame(rows)


# --- Table 4 -----------------------------------------------------------------

def table4() -> pd.DataFrame:
    """External evaluation on Polaris ADME-Fang after retraining.

    The official Polaris scores are read from the archived leaderboard files;
    the interval is a Fisher-z interval on each endpoint's held-out test set.

    The gap is measured against the best *competing* submission, not the top of
    the board. On RLM_CLint and HPPB the board is topped by our own LateFusion-k5
    entry, so a gap to the board top would be trivially zero on two of six
    endpoints and would read as a tie rather than a lead.
    """
    rank = pd.read_csv(POLARIS / "polaris_official_submitted_rank.csv")
    meta = pd.read_csv(ASSETS / "tableS5c_polaris_endpoints.csv")
    n_test = dict(zip(meta["Endpoint"], meta["n (test)"]))
    competitor = dict(zip(meta["Endpoint"], meta["best competing submission"]))
    competitor_r = dict(zip(meta["Endpoint"], meta["best competing Pearson r"]))
    # The rank file labels permeability as "MDR1_ER (perm)".
    key = lambda b: b.split(" ")[0]

    rows = []
    for _, r in rank.iterrows():
        endpoint = key(r.benchmark)
        n = int(n_test[endpoint])
        our_r = float(r.our_pearson)
        lo, hi = M.fisher_ci(our_r, n)
        best_r = float(competitor_r[endpoint])
        rows.append({
            "endpoint": endpoint,
            "polaris_slug": r.slug,
            "n_test": n,
            "tetra_fuse_r": our_r,
            "ci_low": lo, "ci_high": hi,
            "rank": int(r["rank"]), "n_entries": int(r.n_entries),
            "best_competing_submission": competitor[endpoint],
            "best_competing_r": best_r,
            "gap_to_best_competitor": our_r - best_r,
            "best_competing_within_ci": bool(lo <= best_r <= hi),
        })
    out = pd.DataFrame(rows)
    out.attrs["mean_r"] = float(out.tetra_fuse_r.mean())
    out.attrs["n_within_ci"] = int(out.best_competing_within_ci.sum())
    out.attrs["n_top4"] = int((out["rank"] <= 4).sum())
    return out


# --- writer ------------------------------------------------------------------

def build_all(outdir: Path | None = None) -> dict:
    """Write the main-text tables as CSV and return them."""
    outdir = Path(outdir) if outdir else E.TABLES
    outdir.mkdir(parents=True, exist_ok=True)
    panel = P.build()
    out = {"table1": table1(), "table2": table2(panel), "table3": table3(),
           "table4": table4()}
    for name, df in out.items():
        df.to_csv(outdir / f"{name}.csv", index=False)
    return out
