"""Diversity, distinctiveness, quality and ambiguity.

The paper keeps two things strictly apart, and conflating them is the easiest
way to misread it.

diversity
    Dimensionless. ``1 - mean pairwise correlation`` of member predictions. The
    correlation matrix is formed per (task, seed) and the matrices are averaged
    **arithmetically**. Fisher-z averaging gives different numbers and is not
    what the paper reports.

ambiguity
    In norm_score units. The Krogh-Vedelsby term: ensemble score minus mean
    member score, i.e. how much the ensemble gains over its average member.

Quality is the mean member norm_score and is the other axis of the opposition.
Each task contributes exactly five seeds, so averaging the per-task matrices
over the 21 tasks is the same as averaging over all 105 (task, seed) cells; the
per-task matrices are what the regression panel needs.

One further convention is documented at ``_cells`` below: a SMILES that appears
twice inside one (task, seed) group stays as two rows, here and in scoring
alike.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from . import engine as E

_IDX = {m: i for i, m in enumerate(E.MODELS)}

def _vectors(y: np.ndarray, P: np.ndarray, kind: str) -> np.ndarray:
    """Prediction matrix or residual matrix, as columns over MODELS."""
    if kind == "pred":
        return P
    if kind == "resid":
        return P - y[:, None]
    raise ValueError(f"kind must be 'pred' or 'resid', not {kind!r}")


#: A SMILES can appear more than once inside one (task, seed) group -- 2,366
#: rows, 1.9% of the table, spread over all 21 tasks. They are replicate
#: measurements: the label differs, the SMILES does not, so every model emits
#: the same prediction twice for the pair.
#:
#: Those rows stay separate here, exactly as they do in scoring
#: (``engine._grouped``), because the benchmark row is the unit of evaluation
#: throughout the paper and correlation and scoring must agree on what a row is.
#: This is the single convention of the whole package; nothing selects it per
#: quantity.
#:
#: Averaging the duplicates first is the defensible alternative -- a molecule
#: counted twice weighs twice in the pairwise agreement between two models --
#: and some of the original analysis scripts did it while others did not. That
#: mixture is not reproduced. Merging moves Tetra-Fuse's diversity from 0.233 to
#: 0.231, every per-model uniqueness and Table 4 coefficient by up to 0.003 and
#: the residual correlation by 0.012, and no sign, ordering or significance
#: verdict in the paper changes either way.
@lru_cache(maxsize=4)
def _cells(split: str) -> dict:
    """{(task, seed): (y_true, prediction matrix)}, one row per benchmark row."""
    w = E.predictions()
    w = w[w.split == split]
    out = {}
    for (task, seed), g in w.groupby(["task", "seed"], sort=False):
        a = g.set_index(["smiles", "rid"])[E.MODELS + ["y_true"]]
        out[(task, int(seed))] = (a["y_true"].to_numpy(float),
                                  a[E.MODELS].to_numpy(float))
    return out


@lru_cache(maxsize=8)
def corr_by_task(split: str = "test", kind: str = "pred",
                 metric: str = "pearson") -> dict:
    """{task: 10x10 correlation matrix}, averaged arithmetically over the 5 seeds."""
    cells = _cells(split)
    out = {}
    for task in E.tasks():
        mats = [
            pd.DataFrame(_vectors(y, P, kind), columns=E.MODELS)
            .corr(method=metric).to_numpy(float)
            for (t, _), (y, P) in cells.items() if t == task
        ]
        out[task] = np.nanmean(np.stack(mats), axis=0)
    return out


@lru_cache(maxsize=8)
def corr_overall(split: str = "test", kind: str = "pred",
                 metric: str = "pearson") -> np.ndarray:
    """One 10x10 matrix over MODELS, averaged over all (task, seed) cells.

    This is exactly the mean of ``corr_by_task``: the same rows under the same
    duplicate convention, differing only in how far the averaging goes.
    """
    by_task = corr_by_task(split, kind, metric)
    return np.nanmean(np.stack([by_task[t] for t in E.tasks()]), axis=0)


@lru_cache(maxsize=8)
def corr_seed_averaged(split: str = "test", kind: str = "pred",
                       metric: str = "pearson") -> np.ndarray:
    """The same matrix on the seed-averaged track.

    Each model is first averaged over its five runs, a correlation matrix is
    formed per task, and the 21 matrices are averaged. This is the secondary
    convention of Table S13 and the lower half of Figure S3. Duplicate rows
    stay separate, as in ``_cells``.
    """
    w = E.predictions()
    w = w[w.split == split]
    mats = []
    for task, g in w.groupby("task", sort=False):
        a = g.groupby(["smiles", "rid"])[E.MODELS + ["y_true"]].mean()
        X = _vectors(a["y_true"].to_numpy(float), a[E.MODELS].to_numpy(float), kind)
        mats.append(pd.DataFrame(X, columns=E.MODELS).corr(method=metric).to_numpy(float))
    return np.nanmean(np.stack(mats), axis=0)


def _submatrix(cube: np.ndarray, members) -> np.ndarray:
    ix = [_IDX[m] for m in members]
    return cube[np.ix_(ix, ix)]


def mean_pairwise_corr(members, cube: np.ndarray) -> float:
    """Mean of the strict upper triangle of the members' submatrix."""
    k = len(members)
    if k < 2:
        return float("nan")
    sub = _submatrix(cube, members)
    return float(sub[np.triu_indices(k, 1)].mean())


def diversity(members, split: str = "test", kind: str = "pred",
              metric: str = "pearson", task: str | None = None) -> float:
    """1 - mean pairwise correlation. Dimensionless.

    With ``task`` given, uses that task's matrix; otherwise the 21-task average.
    """
    cube = (corr_by_task(split, kind, metric)[task] if task
            else corr_overall(split, kind, metric))
    return 1.0 - mean_pairwise_corr(members, cube)


def distinctiveness(cube: np.ndarray | None = None, split: str = "test",
                    kind: str = "pred", metric: str = "pearson") -> pd.Series:
    """Per-model distinctiveness: 1 - mean correlation with the other nine.

    This is the "mean prediction distance to the other nine models" of
    Figure 4a and the uniqueness column of Table S13.
    """
    C = corr_overall(split, kind, metric) if cube is None else cube
    n = C.shape[0]
    off_mean = (C.sum(axis=1) - np.diag(C)) / (n - 1)
    return pd.Series(1.0 - off_mean, index=E.MODELS, name="distinctiveness")


def quality(members, split: str = "test", track: str = "matched",
            task: str | None = None) -> float:
    """Mean member norm_score, each member scored on its own."""
    if task:
        return float(np.mean([E.score([m], task, split, track) for m in members]))
    return float(np.mean([E.mean_score([m], split, track) for m in members]))


def best_member(members, split: str = "test", track: str = "matched",
                task: str | None = None) -> float:
    """Highest single-member norm_score in the subset."""
    if task:
        return float(max(E.score([m], task, split, track) for m in members))
    return float(max(E.mean_score([m], split, track) for m in members))


def ambiguity(members, split: str = "test", track: str = "matched",
              task: str | None = None) -> float:
    """Ensemble score minus mean member score, in norm_score units."""
    ens = E.score(members, task, split, track) if task else E.mean_score(members, split, track)
    return ens - quality(members, split, track, task)


def fisher_ci(r: float, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Fisher-z confidence interval for a Pearson correlation of n pairs."""
    from scipy.stats import norm as _norm
    z = np.arctanh(r)
    se = 1.0 / np.sqrt(n - 3)
    crit = _norm.ppf(1 - alpha / 2)
    return float(np.tanh(z - crit * se)), float(np.tanh(z + crit * se))
