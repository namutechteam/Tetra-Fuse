"""Main-text tables: Table 1 (editorial asset), Tables 2-4 (computed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import engine as E
from . import measures as M
from . import panel as P

ASSETS = Path(__file__).resolve().parent / "assets"
POLARIS = E.ROOT / "data" / "polaris_external"


# --- Table 1 -----------------------------------------------------------------

def table1() -> pd.DataFrame:
    """Position of this study relative to prior work.

    Editorial: a reading of the cited literature, not a computation. Shipped as
    an asset so that the table in the repository and the table in the paper
    cannot drift apart.
    """
    return pd.read_csv(ASSETS / "table1_positioning.csv")


# --- Table 2 -----------------------------------------------------------------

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


def table2(split: str = "test", track: str = "matched") -> pd.DataFrame:
    """Ten base models: score, per-task wins, inference cost, membership."""
    wins = per_task_wins(split)
    rows = [{
        "base_model": E.LABEL[m],
        "encoder": E.ENCODER[m],
        "paradigm": E.PARADIGM[m].upper(),
        "encoder_forward_passes": E.PASSES[m],
        "norm_score": E.mean_score([m], split, track),
        "per_task_wins": wins[m],
        "selected_member": "yes" if m in E.TETRA_FUSE else "",
    } for m in E.MODELS]
    out = pd.DataFrame(rows).sort_values("norm_score", ascending=False, ignore_index=True)
    assert abs(out.per_task_wins.sum() - len(E.tasks())) < 1e-9, "wins must sum to 21"
    return out


# --- Table 3 -----------------------------------------------------------------

def table3() -> pd.DataFrame:
    """External validation on Polaris ADME-Fang.

    The official Polaris scores are read from the archived leaderboard files;
    the confidence interval is a Fisher-z interval on the held-out test set of
    each endpoint, and the final column states whether the best competing
    submission falls inside it.
    """
    rank = pd.read_csv(POLARIS / "polaris_official_submitted_rank.csv")
    meta = pd.read_csv(ASSETS / "tableS5c_polaris_endpoints.csv")
    n_test = dict(zip(meta["Endpoint"], meta["n (test)"]))
    # The rank file labels permeability as "MDR1_ER (perm)".
    key = lambda b: b.split(" ")[0]

    rows = []
    for _, r in rank.iterrows():
        n = int(n_test[key(r.benchmark)])
        lo, hi = M.fisher_ci(float(r.our_pearson), n)
        rows.append({
            "endpoint": key(r.benchmark),
            "polaris_slug": r.slug,
            "n_test": n,
            "tetra_fuse_r": float(r.our_pearson),
            "ci_low": lo, "ci_high": hi,
            "rank": int(r["rank"]), "n_entries": int(r.n_entries),
            "best_submission": r.top_model,
            "best_r": float(r.top_pearson),
            "best_within_ci": bool(lo <= float(r.top_pearson) <= hi),
        })
    out = pd.DataFrame(rows)
    out.attrs["mean_r"] = float(out.tetra_fuse_r.mean())
    out.attrs["n_within_ci"] = int(out.best_within_ci.sum())
    out.attrs["n_top4"] = int((out["rank"] <= 4).sum())
    return out


# --- Table 4 -----------------------------------------------------------------

#: The four specifications of Table 4, in the order the paper prints them.
TABLE4_ROWS = (
    ("Main specification (three terms)", P.SPEC_MAIN, None),
    ("Two terms only", P.SPEC_TWO, None),
    ("D-MPNN.STL excluded (three terms)", P.SPEC_MAIN, "no_dmpnn_stl"),
    ("D-MPNN.STL excluded, k >= 3", P.SPEC_MAIN, "no_dmpnn_stl_k3"),
)


def _subsample(panel: pd.DataFrame, which: str | None) -> pd.DataFrame:
    if which is None:
        return panel
    out = panel[panel.has_dmpnn_stl == 0]
    if which == "no_dmpnn_stl_k3":
        out = out[out.k >= 3]
    return out


def table4(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Two-term regression of quality and diversity, with task-clustered SEs.

    The quality coefficient is expected to bracket 1: the ensemble score is an
    average of member predictions, so a one-unit lift in mean member quality
    should move the ensemble by about one unit. The best-member coefficient is
    expected to bracket 0: if it did not, the ensemble would be tracking its
    best member rather than its average one.
    """
    panel = P.build() if panel is None else panel
    rows = []
    for label, spec, sub in TABLE4_ROWS:
        d = _subsample(panel, sub)
        fit = P.fit(spec, d)
        ci = fit.conf_int()
        row = {"specification": label, "n_subsets": d.combo.nunique(),
               "n_obs": int(fit.nobs), "r_squared": fit.rsquared}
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


# --- writer ------------------------------------------------------------------

def build_all(outdir: Path | None = None) -> dict:
    """Write the main-text tables as CSV and return them."""
    outdir = Path(outdir) if outdir else E.TABLES
    outdir.mkdir(parents=True, exist_ok=True)
    panel = P.build()
    out = {"table1": table1(), "table2": table2(), "table3": table3(),
           "table4": table4(panel)}
    for name, df in out.items():
        df.to_csv(outdir / f"{name}.csv", index=False)
    return out
