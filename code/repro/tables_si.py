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

def note_per_task_wide(split: str = "test", track: str = "matched") -> pd.DataFrame:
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

def note_size_sweep(top: int = 20) -> pd.DataFrame:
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

def note_base_model_scores() -> pd.DataFrame:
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

def note_model_settings() -> pd.DataFrame:
    return pd.read_csv(ASSETS / "tableS4_reproducibility.csv")


def note_reference_assets() -> dict:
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


def note_reference_comparisons() -> pd.DataFrame:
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


def note_same_encoder_controls() -> pd.DataFrame:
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


def note_paradigm_by_encoder() -> pd.DataFrame:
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

def note_design_comparisons(n_resamples: int = 20_000, seed: int = 0) -> pd.DataFrame:
    """The eleven matched-size controlled comparisons in full."""
    return C.table(n_resamples, seed)


# --- S9 ----------------------------------------------------------------------

def note_tetra_fuse_leaderboard() -> pd.DataFrame:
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

def note_pass_budget_frontier(max_budget: int = 14) -> pd.DataFrame:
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

def note_design_factor_fit(panel: pd.DataFrame | None = None) -> pd.DataFrame:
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


def note_design_factor_effects(panel: pd.DataFrame | None = None) -> pd.DataFrame:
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


def note_variance_components() -> pd.DataFrame:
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


def note_score_accounting(k5: pd.DataFrame | None = None) -> pd.DataFrame:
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

def note_diversity_measures() -> dict:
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
    return {"diversity_measures": summary, "diversity_per_model": per_model}


# --- S14 ---------------------------------------------------------------------

def note_combination_level_fit(k5: pd.DataFrame | None = None) -> pd.DataFrame:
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


def note_gap_decomposition(panel: pd.DataFrame | None = None, k5: pd.DataFrame | None = None) -> pd.DataFrame:
    """The Tetra-Fuse to test-label-optimum gap: model prediction vs observation.

    Two specifications bracket the observed gap from either side, which is the
    point: the two-term model reproduces the gap without any design factor.
    """
    panel = P.build() if panel is None else panel
    d = k5_frame() if k5 is None else k5
    s = note_score_accounting(d)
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


def note_partial_correlations() -> pd.DataFrame:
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


def note_lambda_sweep(lam_max: float = 20.0, step: float = 0.02) -> pd.DataFrame:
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


def note_validation_opposition() -> pd.DataFrame:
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



# --- Section 2.3 / 2.4 support ----------------------------------------------
# Claims the revision added to the main text. They had no reproduction here
# before, which is the only reason they are grouped separately: a number in the
# paper that nothing recomputes is a number nobody can check.

#: The only two per-endpoint magnitudes the manuscript prints (Section 2.4).
#: The other 19 endpoints are described there by sign alone, so there is no
#: published number to compare them against. Both printed values differ from
#: what this module recomputes; ``verification/reproduction_notes.md`` records
#: the four specifications that were tried and the size of each gap.
MANUSCRIPT_ENDPOINT_COEFS = {"PPBR_AZ": -0.175, "BBB_Martins": -1.957}


def note_endpoint_diversity_coefficients(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Diversity coefficient fitted separately within each endpoint, all 21 rows.

    Section 2.4 reports the sign of this coefficient for all 21 endpoints and
    prints a magnitude for two of them. The specification is the primary one
    with the endpoint fixed effects removed, because inside a single endpoint
    they are constant; member-count effects are kept.

    All 21 signs reproduce: 19 are positive, and the two negative ones are
    exactly the two the manuscript names. The two printed magnitudes do not
    reproduce, and they are the only published per-endpoint numbers there are
    to check -- see ``verification/reproduction_notes.md``.

    Rows are ordered from the most negative coefficient upwards so the two
    exceptions sit at the top, next to the manuscript values they are meant to
    be read against.
    """
    import statsmodels.formula.api as smf

    panel = P.build() if panel is None else panel
    rows = []
    for task, g in panel.groupby("task", sort=True):
        # ``k`` is passed as a string rather than wrapped in patsy's ``C()``:
        # this module binds ``C`` to the contrasts module, which would shadow it
        # and fail at formula-evaluation time. A string column is categorical to
        # patsy anyway, so the design matrix is the same.
        g = g.assign(k_cat=g.k.astype(str))
        fit = smf.ols("ens ~ quality + best + diversity + k_cat", data=g).fit()
        ci = fit.conf_int()
        coef = float(fit.params["diversity"])
        pval = float(fit.pvalues["diversity"])
        rows.append({"task": task,
                     "diversity_coef": coef,
                     "ci_low": ci.loc["diversity", 0],
                     "ci_high": ci.loc["diversity", 1],
                     "p": pval,
                     "n_obs": int(fit.nobs),
                     "sign": "positive" if coef > 0 else "negative",
                     "ci_excludes_zero": bool(ci.loc["diversity", 0] > 0
                                              or ci.loc["diversity", 1] < 0),
                     "manuscript_value": MANUSCRIPT_ENDPOINT_COEFS.get(task, np.nan)})
    out = (pd.DataFrame(rows)
             .sort_values("diversity_coef", ignore_index=True))
    out["reproduces"] = np.where(
        out.manuscript_value.isna(), "no published magnitude to check",
        np.where((out.diversity_coef - out.manuscript_value).abs() < 5e-3,
                 "yes", "sign only"))
    out.attrs["n_positive"] = int((out.diversity_coef > 0).sum())
    out.attrs["n_negative"] = int((out.diversity_coef < 0).sum())
    out.attrs["n_tasks"] = len(out)
    out.attrs["n_published_magnitudes"] = len(MANUSCRIPT_ENDPOINT_COEFS)
    return out


def note_exclusion_correlations(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Quality-distinctiveness correlation after dropping candidates, and by size.

    Section 2.3 leans on these: if the negative relationship were an artefact of
    one weak model, dropping D-MPNN.STL would remove it. It does not, at either
    level, which is what the first three rows record.

    The size rows read subset quality and diversity off the regression panel.
    Both measures are arithmetic means over the same 21 x 5 task-run cells, so
    averaging a subset's per-task panel rows gives the same number as calling
    ``measures`` on the subset directly -- and the panel is already cached,
    which turns a two-and-a-half minute enumeration into a group-by. The
    assertion below re-derives the k = 5 rows from ``k5_frame`` every time: if
    the two conventions ever stop agreeing, this shortcut must fail loudly
    rather than quietly report half the magnitude.

    Taking ``.first()`` instead of ``.mean()`` is the trap here. It compares one
    arbitrary endpoint rather than the subset as a whole and gives roughly half
    the correlation, which looks plausible enough to go unnoticed.
    """
    panel = P.build() if panel is None else panel
    u = M.distinctiveness()
    q = pd.Series({m: E.mean_score([m]) for m in E.MODELS})
    rows = []
    for drop, label in (([], "all ten base models"),
                        (["stl_dmpnn"], "D-MPNN.STL excluded"),
                        (["stl_dmpnn", "mtl_dmpnn"], "both D-MPNN variants excluded")):
        keep = [m for m in E.MODELS if m not in drop]
        r = float(pearsonr(u.loc[keep].to_numpy(), q.loc[keep].to_numpy()).statistic)
        lo, hi = M.fisher_ci(r, len(keep))
        rows.append({"population": f"base models, {label}", "n": len(keep),
                     "pearson_r": r, "ci_low": lo, "ci_high": hi})

    agg = (panel.groupby(["combo", "k"])[["quality", "diversity"]]
           .mean().reset_index())
    k5 = k5_frame().set_index("combo")
    shortcut = agg[agg.k == 5].set_index("combo")
    shared = k5.index.intersection(shortcut.index)
    assert len(shared) == len(k5), "panel and k5_frame disagree on the k = 5 subsets"
    for col in ("quality", "diversity"):
        gap = float((shortcut.loc[shared, col] - k5.loc[shared, col]).abs().max())
        assert gap < 1e-9, f"panel {col} no longer matches measures ({gap:.2e})"

    for k in range(2, 6):
        g = agg[agg.k == k]
        rows.append({"population": f"subsets of size {k}", "n": len(g),
                     "pearson_r": float(pearsonr(g.quality, g.diversity).statistic),
                     "ci_low": np.nan, "ci_high": np.nan})

    sub = k5[~k5.members.str.contains("D-MPNN\u00b7STL", regex=False)]
    rows.append({"population": "subsets of size 5, D-MPNN.STL excluded",
                 "n": len(sub),
                 "pearson_r": float(pearsonr(sub.quality, sub.diversity).statistic),
                 "ci_low": np.nan, "ci_high": np.nan})
    return pd.DataFrame(rows)


# --- published SI tables S1-S5 -----------------------------------------------
# The revision collapsed fourteen SI tables into five and moved the rest into
# Notes S1-S4. The functions above keep their descriptive names and still
# compute everything; the five functions below assemble exactly what the paper
# prints, so a reader can diff the repository against the published XLSX
# sheet by sheet. The mapping is:
#
#     Table S1  <- note_per_task_wide + note_tetra_fuse_leaderboard + provenance
#     Table S2  <- note_design_comparisons
#     Table S3  <- note_size_sweep
#     Table S4  <- note_reference_comparisons + note_same_encoder_controls
#     Table S5  <- note_model_settings
#
# Everything else (pass-budget frontier, design-factor fits, score accounting,
# diversity measures, lambda sweep, ...) now supports a Note or Figure S4 rather
# than a table of its own, and is written to ``tables/notes_si/``.

#: Presentation order of the eleven predictors in Table S1: the MTL block, then
#: the STL block, then the selected ensemble. D-MPNN leads each block because it
#: is the only encoder trained from scratch and the argument starts there.
S1_MODEL_ORDER = ["mtl_dmpnn", "mtl_chemeleon", "mtl_graphmvp", "mtl_molformer",
                  "mtl_map", "stl_dmpnn", "stl_chemeleon", "stl_graphmvp",
                  "stl_molformer", "stl_map"]


def _s1_task_order() -> list:
    """Tasks grouped by mechanism, alphabetical within a group.

    Sorting is byte order, not case-folded: that is what puts Pgp_Broccatelli
    before hERG and the CYP substrates before Clearance_*, matching the printed
    table. Case-folding here would silently reorder three groups.
    """
    groups = task_groups()
    rank = {g: i for i, g in enumerate(GROUP_ORDER)}
    return sorted(E.tasks(), key=lambda t: (rank.get(groups.get(t), 99), t))


def s1() -> pd.DataFrame:
    """Table S1. Per-task results for the ten base models and Tetra-Fuse.

    One row per (task, predictor), 21 x 11 = 231 rows. The task-level reference
    columns -- leaderboard entry count, archived best -- repeat across the
    eleven predictors of a task; that redundancy is what makes each row
    self-contained when the sheet is filtered or sorted.

    ``dataset_n`` is the source-dataset record count, not the size of the test
    partition. The two differ and the distinction has been confused before: the
    partition sizes are a property of the TDC split, the record count is a
    property of the source dataset.
    """
    groups = task_groups()
    sizes = pd.read_csv(ASSETS / "tableS1_dataset_sizes.csv").set_index("task").n_dataset
    prov = pd.read_csv(ASSETS / "tableS5a_task_provenance.csv")
    source = dict(zip(prov["TDC task"], prov["Primary reference"]))

    rows = []
    for task in _s1_task_order():
        info = E.snapshot()[task]
        best_name, best = max(
            info["models"].items(),
            key=lambda kv: kv[1]["score"] if info["direction"] == "higher"
            else -kv[1]["score"])
        rank, n_entries = E.leaderboard_rank(task, E.raw_matched(E.TETRA_FUSE, task))
        common = {
            "task": task,
            "metric": E.metric_of(task),
            "direction": "higher" if E.higher_is_better(task) else "lower",
            "leaderboard_entries": int(n_entries),
            "archived_best_score": best["score"],
            "archived_best_model": best_name,
            "dataset_n": int(sizes[task]),
            "mechanism_group": groups.get(task, ""),
            "dataset_source": source.get(task, ""),
        }
        for m in S1_MODEL_ORDER:
            raw = E.raw_matched([m], task)
            rows.append({**common, "model": E.LABEL[m], "raw_score": raw,
                         "norm_score": E.norm_score(task, raw),
                         "tetra_fuse_rank": np.nan})
        raw = E.raw_matched(E.TETRA_FUSE, task)
        rows.append({**common, "model": "Tetra-Fuse", "raw_score": raw,
                     "norm_score": E.norm_score(task, raw),
                     "tetra_fuse_rank": int(rank)})

    cols = ["task", "model", "metric", "direction", "raw_score", "norm_score",
            "tetra_fuse_rank", "leaderboard_entries", "archived_best_score",
            "archived_best_model", "dataset_n", "mechanism_group",
            "dataset_source"]
    out = pd.DataFrame(rows)[cols]
    assert len(out) == len(E.tasks()) * (len(E.MODELS) + 1), "expected 21 x 11 rows"
    return out


def s2() -> pd.DataFrame:
    """Table S2. The eleven ensemble-design comparisons.

    ``comparison`` joins the factor and its qualifier into the single label the
    paper prints, so the eleven rows line up with Figure 3 one for one.
    """
    d = note_design_comparisons()
    label = [f"{f} ({t})" if str(t).strip() else f
             for f, t in zip(d.factor, d.detail)]
    return pd.DataFrame({
        "comparison": label,
        "n_arm": d.n_arm, "n_baseline": d.n_baseline,
        "size_matched": d.size_matched,
        "delta": d.delta, "ci_low": d.ci_low, "ci_high": d.ci_high,
        "wins": d.wins, "ties": d.ties, "losses": d.losses,
        "run_mean": d.run_mean, "run_sd": d.run_sd,
        "runs_positive": d.runs_positive,
        "q_bh": d.q_bh,
    }).reset_index(drop=True)


def s3() -> pd.DataFrame:
    """Table S3. Ensemble-size selection from validation scores.

    The published sheet carries the two track means, their per-track
    increments, the sum, and the combined increment that the epsilon = 0.01
    threshold is applied to. The subset counts and the val_comb-ranked variant
    stay in ``note_size_sweep``.
    """
    d = note_size_sweep()
    return pd.DataFrame({
        "k": d.k,
        "matched_seed_mean": d.matched_seed_top20_mean,
        "matched_seed_increment": d.matched_seed_marginal,
        "seed_averaged_mean": d.seed_averaged_top20_mean,
        "seed_averaged_increment": d.seed_averaged_marginal,
        "sum_of_track_means": d.combined_top20_mean,
        "combined_increment": d.combined_marginal,
    }).reset_index(drop=True)


#: Row order of Table S4: each reference predictor on both tracks in turn,
#: then the same-encoder controls. The earlier draft printed all matched-seed
#: rows and then all seed-averaged rows, which separated each pair.
S4_REFERENCE_ORDER = (
    ("Single model", "CheMeleon·STL"),
    ("Single model", "MAP·STL"),
    ("Single model", "D-MPNN·MTL"),
    ("Per-task test oracle", "per-task oracle"),
)


def s4() -> pd.DataFrame:
    """Table S4. Tetra-Fuse against single models, the oracle, and the controls.

    Twelve rows from two computations that are not interchangeable. The first
    eight compare like with like: both arms use the same aggregation track. The
    last four do not -- a same-encoder control averages its five runs before
    scoring, whereas matched-seed Tetra-Fuse combines members inside each run --
    so the track columns are part of the table, not metadata. Holm correction
    was applied within each family separately, which ``correction_family``
    records.
    """
    ref = note_reference_comparisons()
    ctl = note_same_encoder_controls()
    fam_ref = f"Single-model and oracle comparisons ({len(ref)})"
    fam_ctl = f"Same-encoder controls ({len(ctl)})"

    rows = []
    for kind, name in S4_REFERENCE_ORDER:
        for track in ("matched-seed", "seed-averaged"):
            r = ref[(ref.baseline == name) & (ref.track == track)]
            assert len(r) == 1, f"expected one row for {name}/{track}"
            r = r.iloc[0]
            rows.append({
                "baseline_type": kind, "reference_predictor": name,
                "tetra_fuse_track": track, "reference_track": track,
                "reference_norm_score": r.baseline_norm_score,
                "tetra_fuse_norm_score": r.ensemble_norm_score,
                "mean_difference": r.mean_delta,
                "median_difference": r.median_delta,
                "wins": r.wins, "ties": r.ties, "losses": r.losses,
                "wilcoxon_w": r.wilcoxon_W, "p_raw": r.p_raw,
                "p_holm": r.p_holm, "correction_family": fam_ref,
            })
    for _, r in ctl.iterrows():
        rows.append({
            "baseline_type": "Five-run same-encoder ensemble",
            "reference_predictor": r.control_five_run_same_encoder,
            "tetra_fuse_track": "matched-seed", "reference_track": "seed-averaged",
            "reference_norm_score": r.control_norm_score,
            "tetra_fuse_norm_score": r.tetra_fuse_norm_score,
            "mean_difference": r.mean_delta, "median_difference": r.median_delta,
            "wins": r.wins, "ties": r.ties, "losses": r.losses,
            "wilcoxon_w": r.wilcoxon_W, "p_raw": r.p_raw,
            "p_holm": r.p_holm, "correction_family": fam_ctl,
        })
    return pd.DataFrame(rows)


def s5() -> pd.DataFrame:
    """Table S5. Model settings and training conditions (editorial asset)."""
    return note_model_settings()


# --- writer ------------------------------------------------------------------

#: What ``build_all`` writes under ``tables/notes_si/``: the computations the
#: revision no longer prints as tables but whose numbers Notes S1-S4 and
#: Figure S4 still quote.
NOTE_TABLES = {
    "per_task_wide": "note_per_task_wide",
    "size_sweep": "note_size_sweep",
    "base_model_scores": "note_base_model_scores",
    "reference_comparisons": "note_reference_comparisons",
    "same_encoder_controls": "note_same_encoder_controls",
    "paradigm_by_encoder": "note_paradigm_by_encoder",
    "design_comparisons": "note_design_comparisons",
    "tetra_fuse_leaderboard": "note_tetra_fuse_leaderboard",
    "pass_budget_frontier": "note_pass_budget_frontier",
    "variance_components": "note_variance_components",
    "partial_correlations": "note_partial_correlations",
    "lambda_sweep": "note_lambda_sweep",
    "validation_opposition": "note_validation_opposition",
}


def build_all(outdir: Path | None = None) -> dict:
    """Write the published SI tables, plus the note-supporting CSVs.

    ``tables/`` holds exactly what the paper prints. Everything that used to be
    a numbered table and is now quoted inside a Note goes to
    ``tables/notes_si/`` instead of being dropped, so a reader can still check
    a Note's numbers against a file.
    """
    outdir = Path(outdir) if outdir else E.TABLES
    outdir.mkdir(parents=True, exist_ok=True)
    notedir = outdir / "notes_si"
    notedir.mkdir(parents=True, exist_ok=True)
    panel = P.build()
    k5 = k5_frame()

    published = {"tableS1": s1(), "tableS2": s2(), "tableS3": s3(),
                 "tableS4": s4(), "tableS5": s5()}
    for name, df in published.items():
        df.to_csv(outdir / f"{name}.csv", index=False)

    notes = {name: globals()[fn]() for name, fn in NOTE_TABLES.items()}
    notes["exclusion_correlations"] = note_exclusion_correlations(panel)
    notes["endpoint_diversity_coefficients"] = \
        note_endpoint_diversity_coefficients(panel)
    notes["design_factor_fit"] = note_design_factor_fit(panel)
    notes["design_factor_effects"] = note_design_factor_effects(panel)
    notes["score_accounting"] = note_score_accounting(k5)
    notes["combination_level_fit"] = note_combination_level_fit(k5)
    notes["gap_decomposition"] = note_gap_decomposition(panel, k5)
    for key, df in note_reference_assets().items():
        notes[key.replace("tableS5a_", "").replace("tableS5b_", "")
                 .replace("tableS5c_", "")] = df
    notes.update(note_diversity_measures())
    # The positioning table was Table 1 of the earlier draft and is not printed
    # in the revision. It is an editorial reading of the cited literature, so it
    # is copied rather than recomputed, and kept so the claim stays traceable.
    notes["positioning_prior_work"] = pd.read_csv(ASSETS / "table1_positioning.csv")
    for name, df in notes.items():
        df.to_csv(notedir / f"{name}.csv", index=False)

    return {**published, **{f"notes_si/{k}": v for k, v in notes.items()}}
