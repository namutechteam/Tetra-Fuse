"""The eleven matched-size controlled comparisons (Figure 3 and Table S8).

Each comparison pits an arm against a baseline that differs in exactly one
design factor and averages the same number of member predictions, so a score
difference cannot be explained by ensemble size. One reference comparison is
deliberately not size-matched and is marked with an asterisk.

Where a baseline is "the best" configuration of its class, "best" means the
highest validation norm_score on the matched-seed track within that class --
never the test score. The member lists below are pinned rather than re-selected
at run time so that the comparison a reader reproduces is the one the paper
reports; ``verify_selection()`` re-derives each selected baseline from
validation data and checks that it still picks the pinned list.

Two independent replication axes are reported, as in the paper:

* a task-level bootstrap over the 21 endpoints (percentile interval), which
  asks whether the difference survives resampling the endpoint set;
* the five training runs scored separately, which asks whether it survives
  resampling the training randomness.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import engine as E

# --- member lists ------------------------------------------------------------

ASSIGNED_4 = ["mtl_dmpnn", "mtl_molformer", "stl_chemeleon", "stl_graphmvp"]
UNIFORM_STL_4 = ["stl_dmpnn", "stl_molformer", "stl_chemeleon", "stl_graphmvp"]
UNIFORM_MTL_4 = ["mtl_dmpnn", "mtl_molformer", "mtl_chemeleon", "mtl_graphmvp"]
ASSIGNED_3 = ["mtl_molformer", "stl_chemeleon", "stl_graphmvp"]        # D-MPNN dropped
UNIFORM_STL_3 = ["stl_molformer", "stl_chemeleon", "stl_graphmvp"]
UNIFORM_MTL_3 = ["mtl_molformer", "mtl_chemeleon", "mtl_graphmvp"]

#: Validation-best 4-member subset spanning exactly two encoders, no MAP.
BEST_2ENC_4 = ["mtl_graphmvp", "mtl_molformer", "stl_graphmvp", "stl_molformer"]
#: Validation-best 5-member subset spanning two encoders plus one MAP member.
BEST_2ENC_5 = ["mtl_chemeleon", "mtl_graphmvp", "stl_chemeleon", "stl_graphmvp", "stl_map"]
#: Validation-best STL encoder member not already in ASSIGNED_4, standing in
#: for the feature-fusion member at equal size.
ALT_FIFTH = ASSIGNED_4 + ["stl_molformer"]

TETRA_FUSE = E.TETRA_FUSE                                   # ASSIGNED_4 + MAP.STL
STL_PLUS_MAP = UNIFORM_STL_4 + ["stl_map"]
MTL_PLUS_MAP = UNIFORM_MTL_4 + ["stl_map"]                  # same MAP member on both arms
#: Reference single model: the strongest single encoder on validation.
REFERENCE_SINGLE = ["stl_chemeleon"]


@dataclass(frozen=True)
class Contrast:
    factor: str
    detail: str
    arm: tuple
    baseline: tuple
    size_matched: bool = True
    #: Published Delta, used only by ``verify()`` as a regression test.
    published: float | None = None


CONTRASTS: tuple[Contrast, ...] = (
    Contrast("Encoder breadth", "vs best 2-encoder pair",
             tuple(ASSIGNED_4), tuple(BEST_2ENC_4), True, +0.074),
    Contrast("Encoder breadth", "+MAP both arms",
             tuple(TETRA_FUSE), tuple(BEST_2ENC_5), True, +0.019),
    Contrast("Paradigm assignment vs uniform STL", "",
             tuple(ASSIGNED_4), tuple(UNIFORM_STL_4), True, +0.155),
    Contrast("Paradigm assignment vs uniform STL", "+MAP both arms",
             tuple(TETRA_FUSE), tuple(STL_PLUS_MAP), True, +0.145),
    Contrast("Paradigm assignment vs uniform MTL", "",
             tuple(ASSIGNED_4), tuple(UNIFORM_MTL_4), True, +0.040),
    Contrast("Paradigm assignment vs uniform MTL", "+MAP both arms",
             tuple(TETRA_FUSE), tuple(MTL_PLUS_MAP), True, +0.013),
    Contrast("Paradigm assignment, D-MPNN excluded", "vs uniform STL",
             tuple(ASSIGNED_3), tuple(UNIFORM_STL_3), True, +0.036),
    Contrast("Paradigm assignment, D-MPNN excluded", "vs uniform MTL",
             tuple(ASSIGNED_3), tuple(UNIFORM_MTL_3), True, +0.007),
    Contrast("Feature-fusion member", "vs fifth member of the alternative paradigm",
             tuple(TETRA_FUSE), tuple(ALT_FIFTH), True, +0.024),
    Contrast("Feature-fusion member", "vs the four encoders alone",
             tuple(TETRA_FUSE), tuple(ASSIGNED_4), True, +0.022),
    Contrast("Encoder diversification", "four STL encoders vs best single model",
             tuple(UNIFORM_STL_4), tuple(REFERENCE_SINGLE), False, +0.043),
)


# --- selection rules, re-derived from validation data ------------------------

def _val_best(classes, track: str = "matched") -> list:
    """The member list in ``classes`` with the highest validation norm_score."""
    return list(max(classes, key=lambda ms: E.mean_score(list(ms), "val", track)))


def verify_selection() -> pd.DataFrame:
    """Re-derive every validation-selected baseline and compare with the pin."""
    no_map = [m for m in E.MODELS if not m.endswith("_map")]
    cls4 = [ms for ms in itertools.combinations(no_map, 4)
            if len({E.ENCODER[m] for m in ms}) == 2]
    cls5 = [ms for ms in itertools.combinations(E.MODELS, 5)
            if sum(m.endswith("_map") for m in ms) == 1
            and len({E.ENCODER[m] for m in ms if not m.endswith("_map")}) == 2]
    alt_stl = [tuple(ASSIGNED_4 + [m]) for m in no_map
               if m.startswith("stl_") and m not in ASSIGNED_4]
    singles = [(m,) for m in no_map]
    checks = [
        ("BEST_2ENC_4", BEST_2ENC_4, _val_best(cls4)),
        ("BEST_2ENC_5", BEST_2ENC_5, _val_best(cls5)),
        ("ALT_FIFTH", ALT_FIFTH, _val_best(alt_stl)),
        ("REFERENCE_SINGLE", REFERENCE_SINGLE, _val_best(singles)),
    ]
    return pd.DataFrame(
        [(n, sorted(p) == sorted(d), ", ".join(E.LABEL[m] for m in d))
         for n, p, d in checks],
        columns=["pinned", "matches_validation_rule", "derived"],
    )


# --- the two replication axes ------------------------------------------------

def per_task_delta(c: Contrast, split: str = "test", track: str = "matched") -> pd.Series:
    """Arm minus baseline norm_score, task by task."""
    return (E.per_task(list(c.arm), split, track)
            - E.per_task(list(c.baseline), split, track))


def _score_one_run(members, seed: int, split: str = "test") -> float:
    """Mean norm_score of one run: combine within seed, normalize per task."""
    cols = [E.MODELS.index(m) for m in members]
    vals = []
    for task in E.tasks():
        y, P = E._grouped(split)[task][seed]
        raw = E.raw_metric(E.metric_of(task), y, P[:, cols].mean(axis=1))
        vals.append(E.norm_score(task, raw))
    return float(np.mean(vals))


def bootstrap(delta: pd.Series, n_resamples: int = 20_000, seed: int = 0,
              alpha: float = 0.05) -> dict:
    """Percentile interval and two-sided p value, resampling the 21 endpoints.

    The p value is the usual two-sided bootstrap proportion: twice the smaller
    tail of the resampled mean about zero, clipped at 1 and floored at
    ``1 / n_resamples`` so that it is never reported as exactly zero.
    """
    x = delta.to_numpy(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(x), size=(n_resamples, len(x)))
    means = x[draws].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    tail = min((means <= 0).mean(), (means >= 0).mean())
    p = min(1.0, max(2 * tail, 1.0 / n_resamples))
    return {"mean": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi), "p": p}


def run_replication(c: Contrast, split: str = "test") -> dict:
    """The same difference recomputed inside each of the five training runs."""
    seeds = sorted(E._grouped(split)[E.tasks()[0]])
    d = [_score_one_run(c.arm, s, split) - _score_one_run(c.baseline, s, split)
         for s in seeds]
    d = np.asarray(d, float)
    return {"run_mean": float(d.mean()), "run_sd": float(d.std(ddof=1)),
            "runs_positive": int((d > 0).sum()), "n_runs": len(d)}


def benjamini_hochberg(p: np.ndarray) -> np.ndarray:
    """BH step-up adjusted p values, order preserved."""
    p = np.asarray(p, float)
    n = p.size
    order = np.argsort(p)
    q = np.empty(n)
    running = 1.0
    for rank, i in reversed(list(enumerate(order, start=1))):
        running = min(running, p[i] * n / rank)
        q[i] = running
    return q


def table(n_resamples: int = 20_000, seed: int = 0) -> pd.DataFrame:
    """Table S8 / Figure 3: every comparison with both replication axes."""
    rows = []
    for c in CONTRASTS:
        d = per_task_delta(c)
        bs = bootstrap(d, n_resamples, seed)
        rr = run_replication(c)
        wins = int((d > 0).sum())
        losses = int((d < 0).sum())
        rows.append({
            "factor": c.factor, "detail": c.detail,
            "n_arm": len(c.arm), "n_baseline": len(c.baseline),
            "size_matched": c.size_matched,
            "arm_members": E.pretty(c.arm), "baseline_members": E.pretty(c.baseline),
            "delta": bs["mean"], "ci_low": bs["ci_low"], "ci_high": bs["ci_high"],
            "wins": wins, "ties": len(d) - wins - losses, "losses": losses,
            "run_mean": rr["run_mean"], "run_sd": rr["run_sd"],
            "runs_positive": f"{rr['runs_positive']}/{rr['n_runs']}",
            "p_bootstrap": bs["p"], "published_delta": c.published,
        })
    out = pd.DataFrame(rows)
    out["q_bh"] = benjamini_hochberg(out.p_bootstrap.to_numpy())
    return out
