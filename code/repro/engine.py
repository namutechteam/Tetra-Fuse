"""Scoring engine for the quality-diversity paper.

Everything in this package is derived from ``data/recompute_data``; no summary
number is hard-coded. The three conventions below are the ones the paper
depends on, and getting any of them wrong changes the published values.

norm_score
    For one task, the fraction of registered TDC leaderboard entries that a
    model strictly beats, read off a single archived snapshot. Ties count as
    not beaten. The denominator is the number of registered entries for that
    task (16-26), identical for every model being scored.

matched-seed (the primary track)
    Member predictions are combined within one split seed, the raw task metric
    is computed per seed, the five per-seed metrics are averaged, and the mean
    is normalized once. This mirrors the leaderboard's own per-run convention.
    Normalizing per seed and averaging afterwards is a different quantity.

seed-averaged (the secondary track)
    Each model's predictions are first averaged across its five runs, the
    averaged predictions are combined across models, and the result is scored
    once.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, roc_auc_score

# --- repository layout -------------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "recompute_data"
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"

# --- the ten base models -----------------------------------------------------

MODELS = [
    "mtl_chemeleon", "mtl_dmpnn", "mtl_graphmvp", "mtl_molformer", "mtl_map",
    "stl_chemeleon", "stl_dmpnn", "stl_graphmvp", "stl_molformer", "stl_map",
]

LABEL = {
    "mtl_chemeleon": "CheMeleon·MTL", "mtl_dmpnn": "D-MPNN·MTL",
    "mtl_graphmvp": "GraphMVP·MTL", "mtl_molformer": "MoLFormer·MTL",
    "mtl_map": "MAP·MTL", "stl_chemeleon": "CheMeleon·STL",
    "stl_dmpnn": "D-MPNN·STL", "stl_graphmvp": "GraphMVP·STL",
    "stl_molformer": "MoLFormer·STL", "stl_map": "MAP·STL",
}

#: Encoder forward passes per prediction. MAP runs all three of its backbones.
PASSES = {m: (3 if m.endswith("_map") else 1) for m in MODELS}

ENCODER = {m: m.split("_")[1] for m in MODELS}
PARADIGM = {m: m.split("_")[0] for m in MODELS}

#: The five members selected on validation alone (Section 2.4).
TETRA_FUSE = ["mtl_dmpnn", "mtl_molformer", "stl_chemeleon", "stl_graphmvp", "stl_map"]

#: Bioavailability_Ma is an MTL auxiliary task only; its archived leaderboard
#: entry duplicates the Pgp_Broccatelli board, so it cannot be rank-normalized.
EXCLUDED_TASK = "Bioavailability_Ma"


# --- leaderboard snapshot ----------------------------------------------------

@lru_cache(maxsize=1)
def snapshot() -> dict:
    """The archived TDC leaderboard snapshot, keyed by task."""
    raw = json.loads((DATA / "tdc_leaderboard_snapshot.json").read_text())
    return {k: v for k, v in raw.items() if isinstance(v, dict)}


@lru_cache(maxsize=1)
def tasks() -> list[str]:
    """The 21 evaluable tasks, sorted."""
    return sorted(t for t in snapshot() if t != EXCLUDED_TASK)


def metric_of(task: str) -> str:
    return snapshot()[task]["metric"]


def higher_is_better(task: str) -> bool:
    return snapshot()[task]["direction"] == "higher"


def raw_metric(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if name == "mae":
        return float(np.mean(np.abs(y_true - y_pred)))
    if name == "auroc":
        return float(roc_auc_score(y_true, y_pred))
    if name == "auprc":
        return float(average_precision_score(y_true, y_pred))
    if name == "spearman":
        return float(spearmanr(y_true, y_pred).statistic)
    raise ValueError(f"unknown metric: {name}")


def norm_score(task: str, value: float) -> float:
    """Fraction of archived leaderboard entries strictly beaten. Ties do not count."""
    info = snapshot()[task]
    scores = [m["score"] for m in info["models"].values()]
    hi = info["direction"] == "higher"
    beaten = sum(1 for s in scores if (value > s if hi else value < s))
    return beaten / len(scores)


def leaderboard_rank(task: str, value: float) -> tuple[int, int]:
    """Competition rank of ``value`` among the archived entries, and the entry count."""
    info = snapshot()[task]
    scores = [m["score"] for m in info["models"].values()]
    hi = info["direction"] == "higher"
    better = sum(1 for s in scores if (s > value if hi else s < value))
    return better + 1, len(scores)


# --- per-molecule predictions ------------------------------------------------

@lru_cache(maxsize=1)
def predictions() -> pd.DataFrame:
    """Wide table of per-molecule predictions.

    Columns: task, seed, split, smiles, rid, y_true, then one column per model.

    ``rid`` disambiguates a SMILES that legitimately appears more than once
    inside the same (task, seed, split) group, which happens in PPBR_AZ. The
    inner join across the ten models is taken on (task, seed, split, smiles,
    rid) so that every model contributes a prediction for the same row.
    """
    frames = {}
    keep = set(tasks())
    for m in MODELS:
        d = pd.read_parquet(DATA / "predictions" / f"{m}.parquet")
        d = d[d.task.isin(keep)].copy()
        d["rid"] = d.groupby(["task", "seed", "split", "smiles"]).cumcount()
        frames[m] = d.set_index(["task", "seed", "split", "smiles", "rid"])

    wide = frames[MODELS[0]][["y_true"]].copy()
    for m in MODELS:
        wide[m] = frames[m]["y_pred"]
    return wide.dropna().reset_index()


@lru_cache(maxsize=2)
def _grouped(split: str) -> dict:
    """{task: {seed: (y_true, prediction matrix [n_rows x 10])}} for one split."""
    w = predictions()
    w = w[w.split == split]
    out = {}
    for task, g in w.groupby("task", sort=False):
        out[task] = {
            int(s): (gg["y_true"].to_numpy(float), gg[MODELS].to_numpy(float))
            for s, gg in g.groupby("seed", sort=True)
        }
    return out


@lru_cache(maxsize=2)
def _seed_averaged(split: str) -> dict:
    """{task: (y_true, prediction matrix)} after averaging each model over its runs."""
    w = predictions()
    w = w[w.split == split]
    out = {}
    for task, g in w.groupby("task", sort=False):
        a = g.groupby(["smiles", "rid"])[MODELS + ["y_true"]].mean()
        out[task] = (a["y_true"].to_numpy(float), a[MODELS].to_numpy(float))
    return out


_COL = {m: i for i, m in enumerate(MODELS)}


def raw_matched(members, task: str, split: str = "test") -> float:
    """Combine within each seed, score per seed, average the five scores."""
    cols = [_COL[m] for m in members]
    metric = metric_of(task)
    per_seed = _grouped(split)[task]
    return float(np.mean([
        raw_metric(metric, y, P[:, cols].mean(axis=1)) for y, P in per_seed.values()
    ]))


def raw_seed_averaged(members, task: str, split: str = "test") -> float:
    """Average each model over its runs first, then combine and score once."""
    cols = [_COL[m] for m in members]
    y, P = _seed_averaged(split)[task]
    return raw_metric(metric_of(task), y, P[:, cols].mean(axis=1))


def score(members, task: str, split: str = "test", track: str = "matched") -> float:
    """norm_score of one subset on one task."""
    raw = raw_matched if track == "matched" else raw_seed_averaged
    return norm_score(task, raw(members, task, split))


def per_task(members, split: str = "test", track: str = "matched") -> pd.Series:
    """norm_score of one subset across the 21 tasks."""
    return pd.Series({t: score(members, t, split, track) for t in tasks()}, name="norm_score")


def mean_score(members, split: str = "test", track: str = "matched") -> float:
    return float(per_task(members, split, track).mean())


# --- the 1,023-subset sweep --------------------------------------------------

@lru_cache(maxsize=1)
def sweep() -> pd.DataFrame:
    """``all1023.csv`` with a canonical member key, member list and pass count.

    ``*_within`` is the matched-seed track and ``*_cross`` the seed-averaged
    track; ``val_comb`` is their sum and is the selection criterion of
    Section 2.4.
    """
    a = pd.read_csv(DATA / "all1023.csv")
    a["members"] = a.combo_key.str.split(",").apply(lambda x: [s.strip() for s in x])
    a["key"] = a.members.apply(lambda ms: ",".join(sorted(ms)))
    a["passes"] = a.members.apply(lambda ms: sum(PASSES[m] for m in ms))
    return a


def subset_key(members) -> str:
    return ",".join(sorted(members))


def pretty(members) -> str:
    """Member list as it is printed in the tables: MAP first, then alphabetical."""
    return " + ".join(LABEL[m] for m in sorted(members, key=lambda m: (-PASSES[m], LABEL[m])))
