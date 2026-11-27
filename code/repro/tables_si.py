"""Supporting Information tables S1-S14."""

from __future__ import annotations

import itertools
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon

from . import contrasts as C
from . import engine as E
from . import measures as M
from . import panel as P
from .tables import ASSETS, POLARIS

#: Figure 2a's row order, from Table S5(b).
GROUP_ORDER = ["Oral uptake", "Distribution / CNS", "Interaction liabilities",
               "Metabolic turnover", "Distal safety", "Composite exposure"]


def _group_rows():
    """[(task, group, position within the group)] from the Table S5(b) asset.

    The asset lists the tasks of each group in the order the paper prints them,
    and Figure 2 follows that order rather than an alphabetical one.
    """
    g = pd.read_csv(ASSETS / "tableS5b_mechanism_groups.csv")
    rows = []
    for _, r in g.iterrows():
        pos = 0
        for t in str(r["TDC tasks"]).split(";"):
            t = t.strip()
            if not t:
                continue
            if "(" in t:          # expand "CYP(2C9/2D6/3A4)_Veith"
                head, rest = t.split("(", 1)
                mid, tail = rest.split(")", 1)
                names = [f"{head}{piece}{tail}" for piece in mid.split("/")]
            else:
                names = [t]
            for n in names:
                rows.append((n, r["Mechanism group"], pos))
                pos += 1
    return rows


def task_groups() -> dict:
    """{task: mechanism group} from the Table S5(b) asset."""
    return {t: g for t, g, _ in _group_rows()}


def task_positions() -> dict:
    """{task: position within its mechanism group}."""
    return {t: p for t, _, p in _group_rows()}


def _n_test() -> pd.Series:
    """Molecules per task in the held-out test partition (one seed's worth)."""
    w = E.predictions()
    w = w[(w.split == "test") & (w.seed == w.seed.min())]
    return w.groupby("task").size()


# --- S1 ----------------------------------------------------------------------

def s1(split: str = "test", track: str = "matched") -> pd.DataFrame:
    """Per-task raw and normalized scores for the ten base models."""
    groups, pos, n = task_groups(), task_positions(), _n_test()
    # The full TDC dataset size is not derivable from this repository: only the
    # validation and test partitions ship as predictions, and the TDC scaffold
    # split is not exactly 70/10/20 after deduplication. It is recorded as an
    # asset, with the same standing as the leaderboard snapshot.
    sizes = pd.read_csv(ASSETS / "tableS1_dataset_sizes.csv").set_index("task").n_dataset
    order = {g: i for i, g in enumerate(GROUP_ORDER)}
    rows = []
    for task in sorted(E.tasks(),
                       key=lambda t: (order.get(groups.get(t), 99), pos.get(t, 99))):
        row = {"mechanism_group": groups.get(task, ""), "task": task,
               "n_dataset": int(sizes[task]), "n_test": int(n[task]),
               "metric": E.metric_of(task),
               "direction": "higher" if E.higher_is_better(task) else "lower"}
        for m in E.MODELS:
            raw = E.raw_matched([m], task, split) if track == "matched" \
                else E.raw_seed_averaged([m], task, split)
            row[f"{E.LABEL[m]} raw"] = raw
            row[f"{E.LABEL[m]} norm_score"] = E.norm_score(task, raw)
        rows.append(row)
    return pd.DataFrame(rows)


# --- S2 ----------------------------------------------------------------------

def s2(top: int = 20) -> pd.DataFrame:
    """Ensemble-size sweep and the stopping rule.

    For each member count k, the mean score of the k subsets that rank highest
    on each validation track, and the marginal gain over k - 1. Selection never
    looks at the test labels. The rule stops at the first k whose combined
    marginal gain falls below the previous one -- in this run, after k = 6 the
    combined gain turns negative.
    """
    a = E.sweep()
    rows = []
    for k in range(1, len(E.MODELS) + 1):
        d = a[a.members.apply(len) == k]
        n = min(top, len(d))
        r = {"k": k, "n_subsets": len(d)}
        for col, name in (("val_within", "matched_seed"),
                          ("val_cross", "seed_averaged")):
            r[f"{name}_top{top}_mean"] = d.nlargest(n, col)[col].mean()
        # The paper's "combined" column is the sum of the two track columns,
        # each ranked on its own track. Ranking directly on val_comb selects a
        # different set of 20 and gives a slightly smaller sum, so both are
        # reported; the stopping rule uses the summed column.
        r[f"combined_top{top}_mean"] = (r[f"matched_seed_top{top}_mean"]
                                        + r[f"seed_averaged_top{top}_mean"])
        r[f"val_comb_ranked_top{top}_mean"] = d.nlargest(n, "val_comb").val_comb.mean()
        rows.append(r)
    out = pd.DataFrame(rows)
    for name in ("matched_seed", "seed_averaged", "combined", "val_comb_ranked"):
        out[f"{name}_marginal"] = out[f"{name}_top{top}_mean"].diff()
    return out


# --- S3 ----------------------------------------------------------------------

def s3() -> pd.DataFrame:
    """Validation and held-out-test norm_scores of each base model.

    The quality axis has to transfer from validation to test for the paper's
    selection story to hold; this table is where that is checked.
    """
    rows = []
    for m in E.MODELS:
        vm = E.mean_score([m], "val", "matched")
        vs = E.mean_score([m], "val", "seedavg")
        rows.append({"base_model": E.LABEL[m],
                     "val_matched_seed": vm, "val_seed_averaged": vs,
                     "val_combined": vm + vs,
                     "test_matched_seed": E.mean_score([m], "test", "matched"),
                     "test_seed_averaged": E.mean_score([m], "test", "seedavg")})
    return pd.DataFrame(rows).sort_values("val_combined", ascending=False,
                                          ignore_index=True)


# --- S4, S5 (editorial assets) ----------------------------------------------

def s4() -> pd.DataFrame:
    return pd.read_csv(ASSETS / "tableS4_reproducibility.csv")


def s5() -> dict:
    return {
        "tableS5a_task_provenance": pd.read_csv(ASSETS / "tableS5a_task_provenance.csv"),
        "tableS5b_mechanism_groups": pd.read_csv(ASSETS / "tableS5b_mechanism_groups.csv"),
        "tableS5c_polaris_endpoints": _s5c(),
    }


def _s5c() -> pd.DataFrame:
    """Polaris endpoint detail, with r and its interval recomputed."""
    meta = pd.read_csv(ASSETS / "tableS5c_polaris_endpoints.csv")
    rank = pd.read_csv(POLARIS / "polaris_official_submitted_rank.csv")
    rank["endpoint"] = rank.benchmark.str.split(" ").str[0]
    out = meta.merge(rank, left_on="Endpoint", right_on="endpoint", how="left")
    ci = [M.fisher_ci(r, int(n)) for r, n in zip(out.our_pearson, out["n (test)"])]
    out["ci_low"] = [c[0] for c in ci]
    out["ci_high"] = [c[1] for c in ci]
    # ``top_model`` in the submitted-rank file is the top of the whole board,
    # which on RLM_CLint and HPPB is our own LateFusion-k5 entry and makes the
    # gap trivially zero. The published table compares against the best entry
    # that is not ours, so that column is an asset, and the gap is signed:
    # positive means we lead the best competing submission.
    out["gap_vs_best_competing"] = (out.our_pearson
                                    - out["best competing Pearson r"])
    return out[["Endpoint", "Polaris slug", "Target variable", "n (train+val)",
                "n (test)", "our_pearson", "ci_low", "ci_high", "rank",
                "n_entries", "best competing submission",
                "best competing Pearson r", "gap_vs_best_competing",
                "top_model", "top_pearson"]]


# --- S6 ----------------------------------------------------------------------

def per_task_oracle(split: str = "test", track: str = "matched") -> pd.Series:
    """Highest single-model norm_score on each task. A non-deployable bound."""
    solo = pd.DataFrame({m: E.per_task([m], split, track) for m in E.MODELS})
    return solo.max(axis=1)


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p values, order preserved."""
    p = np.asarray(p, float)
    n = p.size
    order = np.argsort(p)
    q = np.empty(n)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, p[i] * (n - rank)))
        q[i] = running
    return q


def _stars(q: float) -> str:
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else "n.s."


def _signed_rank(delta: pd.Series) -> tuple[float, float]:
    """One-sided Wilcoxon signed-rank statistic (sum of positive ranks) and p.

    ``method="approx"`` is pinned deliberately. SciPy's default would switch to
    the exact distribution whenever a comparison happens to produce no tied
    differences, so two rows of the same table would be computed by different
    methods -- and norm_score, being a coarse rank statistic, produces ties on
    some baselines and not others. The normal approximation with continuity
    correction is applied uniformly instead.
    """
    d = delta[delta != 0]
    if len(d) == 0:
        return float("nan"), 1.0
    res = wilcoxon(d, alternative="greater", zero_method="wilcox", method="approx")
    return float(res.statistic), float(res.pvalue)


def s6a() -> pd.DataFrame:
    """Tetra-Fuse against the deployable single-model baselines and the oracle."""
    rows = []
    for track in ("matched", "seedavg"):
        ens = E.per_task(E.TETRA_FUSE, "test", track)
        cands = [(E.LABEL[m], E.per_task([m], "test", track))
                 for m in ("stl_chemeleon", "stl_map", "mtl_dmpnn")]
        cands.append(("per-task oracle", per_task_oracle("test", track)))
        for name, base in cands:
            d = ens - base
            W, p = _signed_rank(d)
            rows.append({"baseline": name,
                         "track": "matched-seed" if track == "matched" else "seed-averaged",
                         "baseline_norm_score": base.mean(),
                         "ensemble_norm_score": ens.mean(),
                         "mean_delta": d.mean(), "median_delta": d.median(),
                         "wins": int((d > 0).sum()), "ties": int((d == 0).sum()),
                         "losses": int((d < 0).sum()),
                         "wilcoxon_W": W, "p_raw": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p_raw.to_numpy())
    out["significance"] = [_stars(q) for q in out.p_holm]
    return out


def s6b() -> pd.DataFrame:
    """Tetra-Fuse against five-run same-encoder homogeneous ensembles.

    A five-run average of one model is itself an ensemble -- of five runs of the
    same encoder. Scoring it on the seed-averaged track is exactly that
    control, and it is a much stronger baseline than any single run.
    """
    ens = E.per_task(E.TETRA_FUSE, "test", "matched")
    rows = []
    for m in ("stl_chemeleon", "mtl_dmpnn", "mtl_molformer", "stl_graphmvp"):
        base = E.per_task([m], "test", "seedavg")
        d = ens - base
        W, p = _signed_rank(d)
        rows.append({"control_five_run_same_encoder": E.LABEL[m],
                     "control_norm_score": base.mean(),
                     "tetra_fuse_norm_score": ens.mean(),
                     "mean_delta": d.mean(), "median_delta": d.median(),
                     "wins": int((d > 0).sum()), "ties": int((d == 0).sum()),
                     "losses": int((d < 0).sum()), "wilcoxon_W": W, "p_raw": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm(out.p_raw.to_numpy())
    return out


# --- S7 ----------------------------------------------------------------------

#: The four encoders, then MAP. MAP is listed because it too exists in both
#: paradigms, but it is kept last and excluded from the pooled means: it
#: aggregates three encoders, so it is not one encoder under two paradigms, and
#: Figure 2b leaves it out for the same reason.
S7_ROWS = ("chemeleon", "molformer", "graphmvp", "dmpnn", "map")


def s7() -> pd.DataFrame:
    """Learning-paradigm effect per encoder, with MAP shown separately."""
    rows = []
    for enc in S7_ROWS:
        stl = E.mean_score([f"stl_{enc}"])
        mtl = E.mean_score([f"mtl_{enc}"])
        rows.append({"encoder": enc, "STL": stl, "MTL": mtl,
                     "MTL_minus_STL": mtl - stl,
                     "in_pooled_mean": enc != "map"})
    out = pd.DataFrame(rows)
    enc_only = out[out.in_pooled_mean]
    out.attrs["pooled_stl"] = float(enc_only.STL.mean())
    out.attrs["pooled_mtl"] = float(enc_only.MTL.mean())
    return out


# --- S8 ----------------------------------------------------------------------

def s8(n_resamples: int = 20_000, seed: int = 0) -> pd.DataFrame:
    """The eleven matched-size controlled comparisons in full."""
    return C.table(n_resamples, seed)


# --- S9 ----------------------------------------------------------------------

def s9() -> pd.DataFrame:
    """Per-task TDC leaderboard standing of Tetra-Fuse (matched-seed)."""
    rows = []
    for task in E.tasks():
        raw = E.raw_matched(E.TETRA_FUSE, task)
        info = E.snapshot()[task]
        best_name, best = max(
            info["models"].items(),
            key=lambda kv: kv[1]["score"] if info["direction"] == "higher"
            else -kv[1]["score"])
        rank, n = E.leaderboard_rank(task, raw)
        rows.append({"task": task, "metric": E.metric_of(task),
                     "tetra_fuse": raw, "leaderboard_best": best["score"],
                     "leaderboard_best_model": best_name,
                     "rank": rank, "n_entries": n,
                     "norm_score": E.norm_score(task, raw)})
    out = pd.DataFrame(rows).sort_values(["norm_score", "task"],
                                         ascending=[False, True],
                                         ignore_index=True)
    # The published table closes with the across-task mean, which is the
    # headline 0.854 of Section 3.1. Raw metrics are not comparable across
    # tasks, so only the normalized column is aggregated.
    total = {c: np.nan for c in out.columns}
    total.update({"task": "All 21 tasks", "metric": "",
                  "leaderboard_best_model": "",
                  "norm_score": float(out.norm_score.mean())})
    return pd.concat([out, pd.DataFrame([total])], ignore_index=True)


# --- S10 ---------------------------------------------------------------------

def s10(max_budget: int = 14) -> pd.DataFrame:
    """Deployable frontier and test-label upper bound by inference budget.

    The frontier is the test score of the subset with the highest *combined
    validation* score among those fitting the budget -- the only rule a
    deployer could actually follow. The oracle is the highest test score in the
    same budget and is reported strictly as an upper bound. The frontier is not
    monotone in the budget: a larger budget admits subsets that validation
    prefers but that do worse on test.
    """
    a = E.sweep()
    rows = []
    for b in range(1, max_budget + 1):
        d = a[a.passes <= b]
        if d.empty:
            continue
        pick = d.loc[d.val_comb.idxmax()]
        oracle = d.loc[d.test_within.idxmax()]
        rows.append({
            "budget_passes": b,
            "frontier_test_norm_score": float(pick.test_within),
            "frontier_subset": E.pretty(pick.members),
            "frontier_n_members": len(pick.members),
            "frontier_passes": int(pick.passes),
            "oracle_test_norm_score": float(oracle.test_within),
            "oracle_subset": E.pretty(oracle.members),
            "oracle_passes": int(oracle.passes),
            "gap": float(oracle.test_within - pick.test_within),
        })
    return pd.DataFrame(rows)


# --- S11 ---------------------------------------------------------------------

def s11a(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Nested regression: what the two terms explain, and what the four design
    factors add on top.

    The baseline here deliberately omits C(k). Ensemble size is one of the four
    design factors under test, so absorbing it into the baseline would hide
    part of what those factors explain.
    """
    panel = P.build() if panel is None else panel
    base = P.fit(P.SPEC_TWO_NOK, panel)
    aug = P.fit(P.SPEC_AUGMENTED, panel)
    return pd.DataFrame([
        {"model": "ens ~ quality + diversity + C(task)",
         "r_squared": base.rsquared, "delta_r_squared": np.nan},
        {"model": "+ four design factors (C(k), feature-level fusion, "
                  "paradigm mixing, encoder count)",
         "r_squared": aug.rsquared, "delta_r_squared": aug.rsquared - base.rsquared},
    ])


def s11b(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Partial effect of each design factor in the augmented model.

    Encoder count enters as a **categorical**. Entering it linearly does not
    reproduce the paradigm-mixing coefficient, because its effect saturates:
    almost all of the lift is between one and two encoders.
    """
    panel = P.build() if panel is None else panel
    fit = P.fit(P.SPEC_AUGMENTED, panel)
    ci = fit.conf_int()
    rows = []
    for term, label in (("has_map", "feature-level fusion (MAP present)"),
                        ("para_mix", "paradigm mixing")):
        rows.append({"design_factor": label, "partial_effect": fit.params[term],
                     "ci_low": ci.loc[term, 0], "ci_high": ci.loc[term, 1],
                     "p": fit.pvalues[term]})
    enc_terms = [t for t in fit.params.index if t.startswith("C(n_enc)")]
    for t in enc_terms:
        n = t.split("T.")[1].rstrip("]")
        rows.append({"design_factor": f"encoder count = {n} (vs 1)",
                     "partial_effect": fit.params[t],
                     "ci_low": ci.loc[t, 0], "ci_high": ci.loc[t, 1],
                     "p": fit.pvalues[t]})
    # Joint test that the encoder-count contrasts are all zero. The chi-square
    # form on 4 degrees of freedom is what the paper reports; the F form gives
    # 0.19 instead of 0.15, and the verdict is the same either way.
    R = " = 0, ".join(enc_terms) + " = 0"
    out = pd.DataFrame(rows)
    out.attrs["encoder_count_joint_p"] = float(
        np.ravel(fit.wald_test(R, use_f=False, scalar=True).pvalue)[0])
    out.attrs["encoder_count_joint_p_f_form"] = float(
        np.ravel(fit.wald_test(R, use_f=True, scalar=True).pvalue)[0])
    out.attrs["encoder_count_joint_df"] = len(enc_terms)
    return out


def s11c() -> pd.DataFrame:
    """Collinearity diagnostic on the variance of the ensemble score.

    Sample: the 252 five-member combinations, one observation each -- not the
    panel of S11(a) and (b). The components sum to more than 100% because the
    quality-ambiguity covariance is negative; this is a suppression pattern and
    must not be read as a share of variance.
    """
    q, amb, ens = [], [], []
    for ms in itertools.combinations(E.MODELS, 5):
        e = E.mean_score(list(ms))
        qq = M.quality(list(ms))
        ens.append(e); q.append(qq); amb.append(e - qq)
    q, amb, ens = map(np.asarray, (q, amb, ens))
    v = ens.var(ddof=1)
    return pd.DataFrame([
        {"component": "mean member quality", "variance_contribution_pct": 100 * q.var(ddof=1) / v},
        {"component": "ambiguity", "variance_contribution_pct": 100 * amb.var(ddof=1) / v},
        {"component": "quality x ambiguity covariance",
         "variance_contribution_pct": 200 * np.cov(q, amb, ddof=1)[0, 1] / v},
    ])


# --- S12 ---------------------------------------------------------------------

@lru_cache(maxsize=1)
def k5_frame(cache: bool = True) -> pd.DataFrame:
    """The 252 five-member combinations with score, quality and diversity.

    This is the population of Figure 4b, Table S12 and Table S14. It takes a
    minute or two to build from the per-molecule predictions, so it is cached
    next to the regression panel.
    """
    path = P.CACHE / "k5.parquet"
    if cache and path.exists():
        return pd.read_parquet(path)
    rows = []
    for ms in itertools.combinations(E.MODELS, 5):
        rows.append({"combo": ",".join(ms), "members": E.pretty(ms),
                     "test": E.mean_score(list(ms)),
                     "val": E.mean_score(list(ms), "val"),
                     "val_comb": E.mean_score(list(ms), "val", "matched")
                                 + E.mean_score(list(ms), "val", "seedavg"),
                     "quality": M.quality(list(ms)),
                     "quality_val": M.quality(list(ms), "val"),
                     "diversity": M.diversity(list(ms)),
                     "diversity_val": M.diversity(list(ms), "val")})
    out = pd.DataFrame(rows)
    if cache:
        P.CACHE.mkdir(exist_ok=True)
        out.to_parquet(path, index=False)
    return out


def s12(k5: pd.DataFrame | None = None) -> pd.DataFrame:
    """Position of the selected configuration and of the test-label optimum."""
    d = k5_frame() if k5 is None else k5
    # Percentile of a value among the 252, counting the value itself ("weak"
    # convention, as scipy.stats.percentileofscore defaults to).
    pct = lambda col, v: 100.0 * (d[col] <= v).mean()
    sel = d[d.combo == ",".join(sorted(E.TETRA_FUSE, key=E.MODELS.index))].iloc[0]
    orc = d.loc[d.test.idxmax()]
    rows = [
        ("Tetra-Fuse (selected on validation alone)", sel),
        ("Test-label optimum among the 252", orc),
    ]
    out = [{"configuration": name, "test_norm_score": r.test,
            "mean_member_quality": r.quality,
            "quality_percentile": pct("quality", r.quality),
            "member_diversity": r.diversity,
            "diversity_percentile": pct("diversity", r.diversity),
            "members": r.members} for name, r in rows]
    out.append({"configuration": "Mean of the 252", "test_norm_score": d.test.mean(),
                "mean_member_quality": d.quality.mean(), "quality_percentile": 50.0,
                "member_diversity": d.diversity.mean(), "diversity_percentile": 50.0,
                "members": ""})
    return pd.DataFrame(out)


# --- S13 ---------------------------------------------------------------------

def s13() -> dict:
    """The two diversity measures and per-model uniqueness.

    Prediction distance is the primary measure for two reasons: combination
    averages predictions, so it is prediction correlation that governs the
    result; and residual correlation needs labels, which the retraining-free
    diagnostic of Section 4.3 does not have.

    With ten base models a 95% interval excludes zero only for |r| > 0.632, so
    the residual measure's interval covering zero reflects n = 10, not an
    uncertain sign.
    """
    q = pd.Series({m: E.mean_score([m]) for m in E.MODELS})
    rows, uniq = [], {}
    specs = [("prediction distance (primary)", "1 - pairwise prediction correlation",
              "matched-seed", M.corr_overall("test", "pred")),
             ("residual correlation", "1 - pairwise error correlation",
              "matched-seed", M.corr_overall("test", "resid")),
             ("residual correlation", "1 - pairwise error correlation",
              "seed-averaged", M.corr_seed_averaged("test", "resid"))]
    for name, defn, conv, cube in specs:
        u = M.distinctiveness(cube)
        uniq[(name, conv)] = u
        r = pearsonr(u.to_numpy(), q.to_numpy())
        lo, hi = M.fisher_ci(r.statistic, len(E.MODELS))
        rows.append({"measure": name, "definition": defn, "aggregation": conv,
                     "base_level_quality_uniqueness_r": r.statistic,
                     "ci_low": lo, "ci_high": hi, "p": r.pvalue})
    summary = pd.DataFrame(rows)

    pm = uniq[("prediction distance (primary)", "matched-seed")]
    rm = uniq[("residual correlation", "matched-seed")]
    rs = uniq[("residual correlation", "seed-averaged")]
    per_model = pd.DataFrame({
        "model": [E.LABEL[m] for m in E.MODELS],
        "uniqueness_prediction_distance": pm.to_numpy(),
        "norm_score": q.to_numpy(),
        "uniqueness_residual_matched": rm.to_numpy(),
        "uniqueness_residual_seed_averaged": rs.to_numpy(),
    }).sort_values("norm_score", ascending=False, ignore_index=True)

    rho = float(spearmanr(pm.to_numpy(), rm.to_numpy()).statistic)
    # Published as a row of its own in Table S13, so it has to leave the frame
    # as a cell and not only as an attribute.
    summary = pd.concat([summary, pd.DataFrame([{
        "measure": "Rank correlation between the two measures (10 base models)",
        "definition": "", "aggregation": "",
        "base_level_quality_uniqueness_r": rho,
        "ci_low": np.nan, "ci_high": np.nan, "p": np.nan}])],
        ignore_index=True)
    summary.attrs["rank_correlation_between_measures"] = rho
    summary.attrs["threshold_abs_r_for_n10"] = 0.632
    return {"tableS13_measures": summary, "tableS13_per_model": per_model}


# --- S14 ---------------------------------------------------------------------

def s14a(k5: pd.DataFrame | None = None) -> pd.DataFrame:
    """Combination-level reproduction of the 252 five-member subsets.

    One observation per combination, so this is a far coarser test than the
    13,167-row panel -- but it is the level at which a practitioner compares
    candidate ensembles.
    """
    import statsmodels.formula.api as smf
    d = k5_frame() if k5 is None else k5
    rows = []
    for spec, label in (("test ~ quality + diversity",
                         "ens ~ mean member quality + member diversity"),
                        ("test ~ quality",
                         "ens ~ mean member quality (diversity omitted)")):
        f = smf.ols(spec, data=d).fit()
        rows.append({"model": label,
                     "fitted_observed_r": float(np.sqrt(f.rsquared)),
                     "r_squared": f.rsquared})
    return pd.DataFrame(rows)


def s14b(panel: pd.DataFrame | None = None, k5: pd.DataFrame | None = None) -> pd.DataFrame:
    """The Tetra-Fuse to test-label-optimum gap: model prediction vs observation.

    Two specifications bracket the observed gap from either side, which is the
    point: the two-term model reproduces the gap without any design factor.
    """
    panel = P.build() if panel is None else panel
    d = k5_frame() if k5 is None else k5
    s = s12(d)
    sel, orc = s.iloc[0], s.iloc[1]
    dq = orc.mean_member_quality - sel.mean_member_quality
    dd = orc.member_diversity - sel.member_diversity
    rows = []
    for label, sub in (("Main specification, three terms (Table 4 row 1)", None),
                       ("D-MPNN.STL-excluded subsets, three terms (Table 4 row 3)",
                        "no_dmpnn_stl")):
        dd_ = panel if sub is None else panel[panel.has_dmpnn_stl == 0]
        f = P.fit(P.SPEC_MAIN, dd_)
        rows.append({"specification": label,
                     "quality_coef": f.params["quality"],
                     "diversity_coef": f.params["diversity"],
                     "predicted_gap": f.params["quality"] * dq + f.params["diversity"] * dd})
    rows.append({"specification": "Observed", "quality_coef": np.nan,
                 "diversity_coef": np.nan,
                 "predicted_gap": orc.test_norm_score - sel.test_norm_score})
    out = pd.DataFrame(rows)
    out.attrs["delta_quality"] = float(dq)
    out.attrs["delta_diversity"] = float(dd)
    return out


def s14c() -> pd.DataFrame:
    """Partial correlation of ensemble score with diversity, quality held fixed.

    Positive on both validation and test: the validation score already contains
    the benefit of diversity, which is why adding a diversity bonus to the
    selection criterion (panel d) can only hurt.
    """
    def partial(score, div, qual):
        res_s = score - np.polyval(np.polyfit(qual, score, 1), qual)
        res_d = div - np.polyval(np.polyfit(qual, div, 1), qual)
        return float(pearsonr(res_s, res_d).statistic)

    d = k5_frame()
    rows = []
    for cols, label in ((("val", "diversity_val", "quality_val"),
                         "validation"),
                        (("test", "diversity", "quality"),
                         "held-out test")):
        sc, dv, ql = (d[c].to_numpy() for c in cols)
        rows.append({"axis": f"{label} ensemble score ~ {label} diversity | "
                             f"{label} quality",
                     "partial_correlation": partial(sc, dv, ql)})
    return pd.DataFrame(rows)


def s14d(lam_max: float = 20.0, step: float = 0.02) -> pd.DataFrame:
    """Lambda sweep: selection criterion = combined validation score
    + lambda x validation diversity, reselected among the 252 k = 5 subsets.

    Only a handful of switch points exist over the whole sweep, and the test
    score falls at each one. Adding a diversity bonus to a criterion that
    already rewards diversity double-counts it.
    """
    d = k5_frame()
    combos = [tuple(c.split(",")) for c in d.combo]
    vc, vd, te = (d[c].to_numpy() for c in ("val_comb", "diversity_val", "test"))

    rows, prev, start = [], None, 0.0
    lams = np.round(np.arange(0.0, lam_max + step / 2, step), 10)
    for lam in lams:
        pick = int(np.argmax(vc + lam * vd))
        if pick != prev:
            if prev is not None:
                rows.append({"lambda_from": start, "lambda_to": round(lam - step, 10),
                             "selected_subset": E.pretty(combos[prev]),
                             "test_norm_score": te[prev]})
            prev, start = pick, lam
    rows.append({"lambda_from": start, "lambda_to": float(lam_max),
                 "selected_subset": E.pretty(combos[prev]),
                 "test_norm_score": te[prev]})
    return pd.DataFrame(rows)


def s14e() -> pd.DataFrame:
    """Does the opposition show up on validation alone?

    It does: the validation slope is flatter than the test slope, but the sign
    and the verdict are the same, which is what makes the Section 4.3
    diagnostic usable before any test label is seen.
    """
    rows = []
    for split, label in (("val", "validation"), ("test", "held-out test")):
        u = M.distinctiveness(M.corr_overall(split, "pred"))
        q = pd.Series({m: E.mean_score([m], split) for m in E.MODELS})
        r = pearsonr(u.to_numpy(), q.loc[u.index].to_numpy())
        lo, hi = M.fisher_ci(r.statistic, len(E.MODELS))
        rows.append({"quantity": "quality-uniqueness correlation r (n = 10)",
                     "split": label, "value": r.statistic,
                     "ci_low": lo, "ci_high": hi})
    d = k5_frame()
    rows.append({"quantity": "validation-test rank correlation of combination "
                             f"diversity ({len(d)} five-member subsets)",
                 "split": "both",
                 "value": float(spearmanr(d.diversity_val, d.diversity).statistic),
                 "ci_low": np.nan, "ci_high": np.nan})
    return pd.DataFrame(rows)


# --- writer ------------------------------------------------------------------

def build_all(outdir: Path | None = None) -> dict:
    """Write every SI table as CSV and return them."""
    outdir = Path(outdir) if outdir else E.TABLES
    outdir.mkdir(parents=True, exist_ok=True)
    panel = P.build()
    k5 = k5_frame()
    out = {
        "tableS1": s1(), "tableS2": s2(), "tableS3": s3(), "tableS4": s4(),
        **s5(),
        "tableS6a": s6a(), "tableS6b": s6b(), "tableS7": s7(), "tableS8": s8(),
        "tableS9": s9(), "tableS10": s10(),
        "tableS11a": s11a(panel), "tableS11b": s11b(panel), "tableS11c": s11c(),
        "tableS12": s12(k5),
        **s13(),
        "tableS14a": s14a(k5), "tableS14b": s14b(panel, k5),
        "tableS14c": s14c(), "tableS14d": s14d(), "tableS14e": s14e(),
    }
    for name, df in out.items():
        df.to_csv(outdir / f"{name}.csv", index=False)
    return out
