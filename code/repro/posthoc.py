"""Post-hoc member and coalition analyses (Note S1).

These are computed after the primary configuration was fixed and are not
reported in the main text; they are released so that the member-level claims of
Note S1 can be checked.

Leave-one-out asks what a member is worth *in the context of the full
ensemble*. Shapley asks what it is worth averaged over every coalition it could
join, so it is the measure that sees synergies -- a member that is redundant
beside the other four but valuable in smaller coalitions scores near zero on LOO
and above zero on Shapley.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import engine as E


def leave_one_out(members=None, split: str = "test", track: str = "matched") -> pd.DataFrame:
    """Delta norm_score from removing each member, and each LOO ensemble's rank.

    A positive delta means the member contributes positively. The mean
    leaderboard rank is computed on the raw task metrics, under the same
    procedure as the primary configuration.
    """
    members = list(members or E.TETRA_FUSE)
    full = E.mean_score(members, split, track)

    def mean_rank(ms):
        raw = E.raw_matched if track == "matched" else E.raw_seed_averaged
        return float(np.mean([E.leaderboard_rank(t, raw(ms, t, split))[0]
                              for t in E.tasks()]))

    rows = []
    for m in members:
        rest = [x for x in members if x != m]
        s = E.mean_score(rest, split, track)
        rows.append({"member": E.LABEL[m],
                     "ensemble_without_member": s,
                     "loo_delta": full - s,
                     "loo_mean_leaderboard_rank": mean_rank(rest)})
    out = pd.DataFrame(rows).sort_values("loo_delta", ascending=False, ignore_index=True)
    out.attrs["full_ensemble_norm_score"] = full
    out.attrs["full_ensemble_mean_rank"] = mean_rank(members)
    return out


def shapley(members=None, split: str = "test", track: str = "matched") -> pd.DataFrame:
    """Exact Shapley values over all 2^k coalitions.

    Players are the members; the value of a coalition is the mean 21-task
    held-out-test norm_score of its uniform ensemble, with the empty coalition
    set to zero. By the efficiency property the contributions sum to the value
    of the full ensemble, which the function asserts.
    """
    members = list(members or E.TETRA_FUSE)
    k = len(members)
    value = {(): 0.0}
    for r in range(1, k + 1):
        for c in itertools.combinations(members, r):
            value[c] = E.mean_score(list(c), split, track)

    phi = dict.fromkeys(members, 0.0)
    for m in members:
        others = [x for x in members if x != m]
        for r in range(k):
            w = math.factorial(r) * math.factorial(k - r - 1) / math.factorial(k)
            for c in itertools.combinations(others, r):
                with_m = tuple(x for x in members if x in set(c) | {m})
                phi[m] += w * (value[with_m] - value[tuple(c)])

    total = value[tuple(members)]
    assert abs(sum(phi.values()) - total) < 1e-9, "efficiency property violated"
    out = pd.DataFrame({"member": [E.LABEL[m] for m in members],
                        "shapley_value": [phi[m] for m in members]})
    out = out.sort_values("shapley_value", ascending=False, ignore_index=True)
    out.attrs["full_ensemble_norm_score"] = total
    out.attrs["n_coalitions"] = 2 ** k
    return out


def validation_test_reliability() -> pd.DataFrame:
    """Rank agreement between validation selection scores and held-out test
    scores, across all 1,023 subsets and on each track.

    This is what licenses selecting on validation at all: if the orders did not
    agree, the frontier of Figure 6 would be meaningless.
    """
    a = E.sweep()
    rows = []
    for v, t, name in (("val_within", "test_within", "matched-seed"),
                       ("val_cross", "test_cross", "seed-averaged"),
                       ("val_comb", "test_comb", "combined")):
        rows.append({"track": name,
                     "spearman_rho": float(spearmanr(a[v], a[t]).statistic),
                     "n_subsets": len(a)})
    return pd.DataFrame(rows)


def build_all(outdir: Path | None = None) -> dict:
    outdir = Path(outdir) if outdir else E.TABLES
    outdir.mkdir(parents=True, exist_ok=True)
    out = {"posthoc_leave_one_out": leave_one_out(),
           "posthoc_shapley": shapley(),
           "posthoc_validation_test_reliability": validation_test_reliability()}
    for name, df in out.items():
        df.to_csv(outdir / f"{name}.csv", index=False)
    return out
