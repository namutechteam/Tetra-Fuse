"""The regression panel behind Table 4 and Table S11.

627 subsets of size k = 2..5, crossed with the 21 tasks, gives 13,167
observations. Each row carries the ensemble's norm_score on that task and the
four right-hand-side quantities, all computed on the matched-seed track:

    ens        ensemble norm_score
    quality    mean member norm_score
    best       highest single-member norm_score
    diversity  1 - mean pairwise prediction correlation, that task's matrix

plus the four design factors that Table S11 adds on top of the two terms.

Standard errors are clustered on task throughout: the 627 subsets reuse the
same ten base models on the same 21 tasks, so residuals within a task are not
independent.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from . import engine as E
from . import measures as M

CACHE = Path(__file__).resolve().parent / "_cache"

#: Subset sizes in the main analysis population. k = 1 has no diversity and
#: k >= 6 was not enumerated in the paper's panel.
K_RANGE = (2, 3, 4, 5)


def subsets(k_range=K_RANGE) -> list[tuple]:
    return [c for k in k_range for c in itertools.combinations(E.MODELS, k)]


def solo_per_task(split: str = "test", track: str = "matched") -> pd.DataFrame:
    """21 x 10 table of single-model norm_scores."""
    return pd.DataFrame({m: E.per_task([m], split, track) for m in E.MODELS})


def build(split: str = "test", track: str = "matched", cache: bool = True) -> pd.DataFrame:
    """Build (or load) the panel."""
    path = CACHE / f"panel_{split}_{track}.parquet"
    if cache and path.exists():
        return pd.read_parquet(path)

    solo = solo_per_task(split, track)
    corr = M.corr_by_task(split, "pred", "pearson")
    tasks = E.tasks()
    rows = []

    for members in subsets():
        k = len(members)
        ml = list(members)
        iu = np.triu_indices(k, 1)
        encoders = {E.ENCODER[m] for m in ml}
        row_static = (
            ",".join(ml), k,
            int(any(m.endswith("_map") for m in ml)),          # has_map
            int(len({E.PARADIGM[m] for m in ml}) == 2),        # para_mix
            len(encoders),                                     # n_enc
            int("stl_dmpnn" in ml),                            # has_dmpnn_stl
            sum(E.PASSES[m] for m in ml),                      # passes
        )
        for t in tasks:
            sub = M._submatrix(corr[t], ml)
            rows.append((
                *row_static, t,
                E.score(ml, t, split, track),
                float(solo.loc[t, ml].mean()),
                float(solo.loc[t, ml].max()),
                1.0 - float(sub[iu].mean()),
            ))

    panel = pd.DataFrame(rows, columns=[
        "combo", "k", "has_map", "para_mix", "n_enc", "has_dmpnn_stl", "passes",
        "task", "ens", "quality", "best", "diversity",
    ])
    if cache:
        CACHE.mkdir(exist_ok=True)
        panel.to_parquet(path, index=False)
    return panel


#: Table 4's specifications. The two-term model of Table S11(a) deliberately
#: omits C(k): ensemble size is one of the four design factors being tested, so
#: including it in the baseline would absorb part of what the factors explain.
SPEC_MAIN = "ens ~ quality + best + diversity + C(k) + C(task)"
SPEC_TWO = "ens ~ quality + diversity + C(k) + C(task)"
SPEC_TWO_NOK = "ens ~ quality + diversity + C(task)"
#: The augmented model of Table S11. It enters the encoder count as a
#: **categorical**: the effect saturates, so entering it linearly misattributes
#: part of it to paradigm mixing. Member count stays as C(k) here, exactly as in
#: every other specification -- S11(a)'s *baseline* is the one that drops it.
SPEC_AUGMENTED = ("ens ~ quality + diversity + C(k) + C(task)"
                  " + has_map + para_mix + C(n_enc)")


def fit(formula: str, data: pd.DataFrame):
    """OLS with task-clustered robust standard errors."""
    import statsmodels.formula.api as smf
    return smf.ols(formula, data=data).fit(
        cov_type="cluster", cov_kwds={"groups": data["task"]}
    )


def coefficients(model, names) -> pd.DataFrame:
    """Point estimate, 95% interval and p value for the named terms."""
    ci = model.conf_int()
    return pd.DataFrame(
        [(n, model.params[n], ci.loc[n, 0], ci.loc[n, 1], model.pvalues[n])
         for n in names if n in model.params.index],
        columns=["term", "coef", "ci_low", "ci_high", "p"],
    )
