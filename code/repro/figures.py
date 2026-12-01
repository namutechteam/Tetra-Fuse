"""Main-text Figures 2-6 and Supporting Figures S1-S4.

Figure 1 is a hand-drawn schematic of the study design and is shipped as an
asset; nothing in it is computed. Every other figure is drawn here from the
same functions that produce the tables, so a figure and its table cannot
disagree.
"""

from __future__ import annotations

import itertools
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from scipy.stats import pearsonr

from . import contrasts as C
from . import engine as E
from . import measures as M
from . import tables as T
from . import tables_si as S
from .tables import ASSETS, POLARIS

DPI = 300

#: Colorblind-safe palette, dark enough to read in print.
BLUE, ORANGE, GREY, RED = "#2166ac", "#d6604d", "#7f7f7f", "#b2182b"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


#: Short task labels for axis ticks. The full TDC names are in Table S1.
SHORT = {
    "Solubility_AqSolDB": "Solubility", "Caco2_Wang": "Caco2", "HIA_Hou": "HIA",
    "Lipophilicity_AstraZeneca": "Lipophilicity_AZ", "PPBR_AZ": "PPBR_AZ",
    "BBB_Martins": "BBB", "VDss_Lombardo": "VDss", "Pgp_Broccatelli": "Pgp",
    "hERG": "hERG", "CYP2C9_Veith": "CYP2C9", "CYP2D6_Veith": "CYP2D6",
    "CYP3A4_Veith": "CYP3A4",
    "CYP2C9_Substrate_CarbonMangels": "CYP2C9_Substrate",
    "CYP2D6_Substrate_CarbonMangels": "CYP2D6_Substrate",
    "CYP3A4_Substrate_CarbonMangels": "CYP3A4_Substrate",
    "Clearance_Hepatocyte_AZ": "Clearance_Hepatocyte_AZ",
    "Clearance_Microsome_AZ": "Clearance_Microsome_AZ",
    "AMES": "AMES", "DILI": "DILI", "LD50_Zhu": "LD50",
    "Half_Life_Obach": "Half_Life",
}

#: Short group headers for the band labels above the heatmap.
GROUP_SHORT = {
    "Oral uptake": "Oral uptake", "Distribution / CNS": "Distribution/CNS",
    "Interaction liabilities": "Interaction", "Metabolic turnover": "Metabolism",
    "Distal safety": "Safety", "Composite exposure": "Exposure",
}


def _ordered_tasks():
    """Tasks in mechanism-group order, with their group names."""
    groups, pos = S.task_groups(), S.task_positions()
    order = {g: i for i, g in enumerate(S.GROUP_ORDER)}
    ts = sorted(E.tasks(),
                key=lambda t: (order.get(groups.get(t), 99), pos.get(t, 99)))
    return ts, [groups.get(t, "") for t in ts]


def _save(fig, outdir: Path, name: str) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


# --- Figure 1 (asset) --------------------------------------------------------

def _copy_asset(outdir: Path, asset: str, name: str) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    dst = outdir / f"{name}.png"
    shutil.copyfile(ASSETS / asset, dst)
    return dst


def figure1(outdir: Path) -> Path:
    """Study design. A schematic, copied from the assets directory.

    Nothing in it is computed, so it ships as an asset rather than being drawn:
    a figure the code cannot regenerate should not pretend otherwise. The
    vector and print masters (SVG, PDF, TIFF) live with the manuscript sources.
    """
    return _copy_asset(outdir, "figure1_overview.png", "figure1")


def toc_graphic(outdir: Path) -> Path:
    """Table-of-contents graphic.

    Not a numbered figure and not referenced from the text, but it is part of
    what was submitted, so it is shipped here rather than left only with the
    manuscript sources.
    """
    return _copy_asset(outdir, "toc_graphic.png", "toc_graphic")


# --- Figure 2 ----------------------------------------------------------------

def figure2(outdir: Path) -> Path:
    """No single model dominates all tasks.

    (a) Models are rows, ordered by 21-task mean norm_score; tasks are columns,
    grouped by mechanism. The star and red border mark the best model for each
    task on the **original** metric, because norm_score ties too often to name
    a winner. (b) The same scores split by learning paradigm, task by task.
    MAP is excluded from (b): it aggregates three encoders, so it is not one
    encoder under two paradigms.
    """
    tasks, groups = _ordered_tasks()
    models = sorted(E.MODELS, key=lambda m: -E.mean_score([m]))
    H = np.array([[E.score([m], t) for t in tasks] for m in models])

    best = {}
    for t in tasks:
        raw = {m: E.raw_matched([m], t) for m in E.MODELS}
        target = max(raw.values()) if E.higher_is_better(t) else min(raw.values())
        best[t] = [m for m, v in raw.items() if v == target]

    means = np.array([E.mean_score([m]) for m in models])
    wins = T.per_task_wins()[models].to_numpy()

    fig = plt.figure(figsize=(16.5, 13.0))
    gs = fig.add_gridspec(2, 4, width_ratios=[10.0, 1.5, 1.5, 0.3],
                          height_ratios=[1.0, 1.0], hspace=0.42, wspace=0.09)

    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(H, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels([SHORT[t] for t in tasks], rotation=90, fontsize=8)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([E.LABEL[m] for m in models], fontsize=8.5)
    for j, t in enumerate(tasks):
        for m in best[t]:
            i = models.index(m)
            ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False,
                                       edgecolor=RED, linewidth=1.8, zorder=4))
            ax.plot(j, i, marker="*", ms=9, color="white",
                    markeredgecolor="black", markeredgewidth=.5, zorder=5)
    # Mechanism-group separators and band labels.
    for j in range(1, len(tasks)):
        if groups[j] != groups[j - 1]:
            ax.axvline(j - .5, color="white", linewidth=2.4)
    j = 0
    while j < len(tasks):
        k = j
        while k + 1 < len(tasks) and groups[k + 1] == groups[j]:
            k += 1
        ax.text((j + k) / 2, -1.0, GROUP_SHORT.get(groups[j], groups[j]),
                ha="center", va="bottom", fontsize=8.5, style="italic")
        j = k + 1
    ax.set_ylim(len(models) - .5, -1.3)
    ax.set_title("A", loc="left", fontsize=13, fontweight="bold", pad=18)

    axm = fig.add_subplot(gs[0, 1], sharey=ax)
    axm.barh(range(len(models)), means, color=BLUE, height=.62)
    axm.set_xlim(0, 0.78); axm.set_xticks([0.0, 0.5])
    axm.tick_params(labelleft=False)
    axm.set_xlabel("mean\nnorm_score", fontsize=8.5)
    for i, v in enumerate(means):
        axm.text(v + .02, i, f"{v:.3f}", va="center", fontsize=7.5)

    axw = fig.add_subplot(gs[0, 2], sharey=ax)
    axw.barh(range(len(models)), wins, color=ORANGE, height=.62)
    axw.set_xlim(0, 8.6); axw.set_xticks([0, 3, 6])
    axw.tick_params(labelleft=False)
    axw.set_xlabel("# tasks best\n($\\star$, raw score)", fontsize=8.5)
    for i, v in enumerate(wins):
        axw.text(v + .2, i, f"{v:g}", va="center", fontsize=7.5)

    cax = fig.add_subplot(gs[0, 3])
    fig.colorbar(im, cax=cax, label="norm_score (1 = leaderboard best)")

    # (b) per-task STL vs MTL, four encoders.
    axb = fig.add_subplot(gs[1, :])
    encs = ["chemeleon", "molformer", "graphmvp", "dmpnn"]
    stl = np.array([[E.score([f"stl_{e}"], t) for e in encs] for t in tasks])
    mtl = np.array([[E.score([f"mtl_{e}"], t) for e in encs] for t in tasks])
    for j in range(len(tasks)):
        for data, off, c in ((stl[j], -0.19, BLUE), (mtl[j], +0.19, ORANGE)):
            bp = axb.boxplot([data], positions=[j + off], widths=.3,
                             patch_artist=True, manage_ticks=False,
                             medianprops=dict(color="black", linewidth=1.2),
                             whiskerprops=dict(color=c), capprops=dict(color=c),
                             flierprops=dict(markersize=3, markeredgecolor=c))
            bp["boxes"][0].set_facecolor(c); bp["boxes"][0].set_alpha(.55)
            bp["boxes"][0].set_edgecolor(c)
    for j in range(1, len(tasks)):
        if groups[j] != groups[j - 1]:
            axb.axvline(j - .5, color=GREY, linewidth=.9, linestyle=":")
    j = 0
    while j < len(tasks):
        k = j
        while k + 1 < len(tasks) and groups[k + 1] == groups[j]:
            k += 1
        axb.text((j + k) / 2, 1.06, GROUP_SHORT.get(groups[j], groups[j]),
                 ha="center", fontsize=8.5, style="italic")
        j = k + 1
    axb.set_xticks(range(len(tasks)))
    axb.set_xticklabels([SHORT[t] for t in tasks], rotation=45, ha="right",
                        fontsize=8)
    axb.set_xlim(-.7, len(tasks) - .3); axb.set_ylim(-0.04, 1.12)
    axb.set_ylabel("matched-seed norm_score")
    axb.legend(handles=[
        plt.Rectangle((0, 0), 1, 1, facecolor=BLUE, alpha=.55, edgecolor=BLUE,
                      label=f"STL  (pooled $\\mu$ = {stl.mean():.3f})"),
        plt.Rectangle((0, 0), 1, 1, facecolor=ORANGE, alpha=.55, edgecolor=ORANGE,
                      label=f"MTL  (pooled $\\mu$ = {mtl.mean():.3f})"),
    ], loc="lower left", frameon=True, framealpha=.9)
    axb.set_title("B", loc="left", fontsize=13, fontweight="bold", pad=16)
    return _save(fig, outdir, "figure2")


# --- Figure 3 ----------------------------------------------------------------

def figure3(outdir: Path, table: pd.DataFrame | None = None) -> Path:
    """Matched-size comparisons: no design factor holds unconditionally."""
    t = C.table() if table is None else table
    t = t.iloc[::-1].reset_index(drop=True)          # top row at the top
    y = np.arange(len(t))
    ANN_X = 0.268

    fig, ax = plt.subplots(figsize=(9.2, 6.8))
    for i, r in t.iterrows():
        sig = r.q_bh < 0.05
        ax.hlines(i + .16, r.ci_low, r.ci_high, color=BLUE, linewidth=3, alpha=.45)
        ax.plot(r.delta, i + .16, "o", ms=7, color=BLUE,
                markerfacecolor=BLUE if sig else "white", zorder=3)
        ax.hlines(i - .16, r.run_mean - r.run_sd, r.run_mean + r.run_sd,
                  color=ORANGE, linewidth=3, alpha=.45)
        ax.plot(r.run_mean, i - .16, "s", ms=5, color=ORANGE,
                markerfacecolor=ORANGE if sig else "white", zorder=3)
        ax.text(ANN_X, i - .16, f"runs + {r.runs_positive}", fontsize=7.5,
                color=ORANGE, va="center")
        ax.text(ANN_X, i + .16, f"q = {r.q_bh:.3f}" if r.q_bh >= 0.001
                else "q < 0.001", fontsize=7.5, color=BLUE, va="center")

    ax.axvline(0, color="black", linewidth=.9)
    labels = []
    for _, r in t.iterrows():
        star = "" if r.size_matched else " *"
        detail = f"\n{r.detail}" if r.detail else ""
        labels.append(f"{r.factor}{detail}  (n = {r.n_arm}/{r.n_baseline}){star}")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
    ax.set_ylim(-.7, len(t) - .3)
    ax.set_xlim(-0.115, 0.365)
    ax.set_xlabel(r"$\Delta$ norm_score (arm $-$ baseline)")
    ax.legend(handles=[
        Line2D([], [], color=BLUE, marker="o", lw=3, alpha=.6,
               label="21-endpoint bootstrap, 95% (20,000 resamples)"),
        Line2D([], [], color=ORANGE, marker="s", lw=3, alpha=.6,
               label=r"5 training runs, mean $\pm$ 1 SD"),
        Line2D([], [], color="black", marker="o", lw=0, markerfacecolor="black",
               label="filled: excludes zero after BH correction"),
    ], loc="upper center", bbox_to_anchor=(.5, -.12), ncol=3, frameon=False,
        columnspacing=1.4, handletextpad=.5)
    ax.set_title("n = members in arm / baseline.   * not size-matched.",
                 loc="left", fontsize=8, color="#555")
    return _save(fig, outdir, "figure3")


# --- Figure 4 ----------------------------------------------------------------

def figure4(outdir: Path, k5: pd.DataFrame | None = None) -> Path:
    """Quality and diversity move in opposite directions in this configuration."""
    d = S.k5_frame() if k5 is None else k5
    accounting = S.note_score_accounting(d)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))

    u = M.distinctiveness()
    q = pd.Series({m: E.mean_score([m]) for m in E.MODELS})
    r = pearsonr(u.to_numpy(), q.loc[u.index].to_numpy())
    ax1.scatter(u.to_numpy(), q.to_numpy(), s=55, color=BLUE, zorder=3)
    # Several models sit within a hair of each other on the quality axis, so
    # the labels are pushed apart vertically and tied back with leader lines.
    span = float(q.max() - q.min())
    placed = []
    for m in sorted(E.MODELS, key=lambda x: q[x]):
        ytext = q[m] if not placed else max(q[m], placed[-1] + .042 * span)
        placed.append(ytext)
        ax1.annotate(E.LABEL[m], xy=(u[m], q[m]),
                     xytext=(u[m] + .004, ytext), fontsize=7.5, va="center",
                     arrowprops=dict(arrowstyle="-", color=GREY, lw=.5,
                                     shrinkA=0, shrinkB=3))
    xs = np.linspace(u.min() - .005, u.max() + .005, 50)
    ax1.plot(xs, np.polyval(np.polyfit(u.to_numpy(), q.to_numpy(), 1), xs),
             "--", color=GREY, linewidth=1.2)
    ax1.text(.97, .95, f"r = {r.statistic:.2f}", transform=ax1.transAxes,
             ha="right", va="top", fontsize=11)
    ax1.set_xlabel("Distinctiveness (mean prediction distance to the other nine)")
    ax1.set_ylabel("21-task mean test norm_score")
    ax1.set_title("(a) Ten base models", loc="left")

    r2 = pearsonr(d.quality, d.diversity)
    sc = ax2.scatter(d.quality, d.diversity, c=d.test, cmap="viridis",
                     s=26, alpha=.85, linewidths=0)
    fig.colorbar(sc, ax=ax2, label="ensemble test norm_score")
    sel, orc = accounting.iloc[0], accounting.iloc[1]
    ax2.plot(sel.mean_member_quality, sel.member_diversity, "*", ms=20,
             color=RED, markeredgecolor="black", markeredgewidth=.7, zorder=5)
    ax2.annotate(f"Tetra-Fuse  {sel.test_norm_score:.3f}\n"
                 f"quality {sel.quality_percentile:.0f} / "
                 f"diversity {sel.diversity_percentile:.0f}th percentile",
                 (sel.mean_member_quality, sel.member_diversity),
                 textcoords="offset points", xytext=(-12, 16), fontsize=8,
                 ha="right", color=RED)
    ax2.plot(orc.mean_member_quality, orc.member_diversity, "D", ms=10,
             color="black", markeredgecolor="white", markeredgewidth=.7, zorder=5)
    ax2.annotate(f"test-label optimum  {orc.test_norm_score:.3f}\n"
                 f"{orc.quality_percentile:.0f} / {orc.diversity_percentile:.0f}",
                 (orc.mean_member_quality, orc.member_diversity),
                 textcoords="offset points", xytext=(-10, -26), fontsize=8,
                 ha="right")
    ax2.text(.03, .05, f"r = {r2.statistic:.2f}", transform=ax2.transAxes,
             fontsize=11)
    ax2.set_xlabel("Mean member quality")
    ax2.set_ylabel("Member diversity (1 - mean pairwise correlation)")
    ax2.set_title(f"(b) {len(d)} five-member combinations", loc="left")
    fig.tight_layout()
    return _save(fig, outdir, "figure4")


# --- Figure 5 ----------------------------------------------------------------

def figure5(outdir: Path, k5: pd.DataFrame | None = None) -> Path:
    """What limits the attainable level is quality.

    The test score is split into mean member quality and ambiguity, the
    Krogh-Vedelsby term. Ambiguity is nearly identical across the three
    configurations; only quality moves. Note that ambiguity is in norm_score
    units and diversity is dimensionless, so this decomposition is not the
    quality-diversity plane of Figure 4 and the two axes are not comparable in
    magnitude.
    """
    d = S.k5_frame() if k5 is None else k5
    sel = d[d.combo == ",".join(sorted(E.TETRA_FUSE, key=E.MODELS.index))].iloc[0]
    orc = d.loc[d.test.idxmax()]
    rows = [                       # bottom to top, as the paper prints them
        (f"Mean of the {len(d)}\ncombinations", d.quality.mean(),
         d.test.mean() - d.quality.mean()),
        ("Tetra-Fuse\n(validation alone)", sel.quality, sel.test - sel.quality),
        ("Test-label optimum", orc.quality, orc.test - orc.quality),
    ]
    y = np.arange(len(rows))
    qs = np.array([r[1] for r in rows])
    am = np.array([r[2] for r in rows])

    fig, ax = plt.subplots(figsize=(10.0, 4.4))
    ax.barh(y, qs, .5, color=BLUE, label="mean member quality")
    ax.barh(y, am, .5, left=qs, color=ORANGE, label="ambiguity (realized gain)")
    for i in y:
        ax.text(qs[i] / 2, i, f"{qs[i]:.3f}", ha="center", va="center",
                color="white", fontsize=11, fontweight="bold")
        ax.text(qs[i] + am[i] / 2, i, f"{am[i]:.3f}", ha="center", va="center",
                color="white", fontsize=11, fontweight="bold")
        ax.text(qs[i] + am[i] + .012, i, f"{qs[i] + am[i]:.3f}", va="center",
                fontsize=12, fontweight="bold")

    dq, da = qs[2] - qs[1], am[2] - am[1]
    ax.annotate("", xy=(qs[2], 2.42), xytext=(qs[1], 2.42),
                arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.4))
    ax.text((qs[1] + qs[2]) / 2, 2.50, f"quality {dq:+.3f}", ha="center",
            color=BLUE, fontsize=10, fontweight="bold")
    ax.annotate("", xy=(qs[2] + am[2], 2.42), xytext=(qs[1] + am[1], 2.42),
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.4))
    ax.text(qs[2] + am[2] + .015, 2.50,
            f"ambiguity {da:+.3f}\n$\\rightarrow$ total {dq + da:+.3f}",
            fontsize=9.5, va="center")

    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("test norm_score"); ax.set_xlim(0, 1.08)
    ax.set_ylim(-.55, 2.85)
    ax.grid(axis="x", color=GREY, alpha=.25); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, -.38), ncol=2)
    ax.set_title(f"ambiguity varies only between {am.min():.3f} and "
                 f"{am.max():.3f}", loc="left", fontsize=9, color="#555")
    fig.tight_layout()
    return _save(fig, outdir, "figure5")


# --- Figure 6 ----------------------------------------------------------------

def figure6(outdir: Path, frontier: pd.DataFrame | None = None) -> Path:
    """Quality, not diversity, sets the ceiling."""
    t = S.note_pass_budget_frontier() if frontier is None else frontier
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.fill_between(t.budget_passes, t.frontier_test_norm_score,
                    t.oracle_test_norm_score, step="post", color=GREY,
                    alpha=.20, label="gap to the test-label upper bound")
    ax.step(t.budget_passes, t.oracle_test_norm_score, where="post",
            color=GREY, linewidth=1.6, label="test-label upper bound (oracle)")
    ax.plot(t.budget_passes, t.frontier_test_norm_score, "-o", color=BLUE,
            ms=5, linewidth=1.9, label="deployable frontier (validation only)")

    for b, note in ((7, "Tetra-Fuse"), (8, "validation maximum\n(6 members)")):
        row = t[t.budget_passes == b].iloc[0]
        ax.annotate(f"{note}\n{row.frontier_test_norm_score:.3f}",
                    (b, row.frontier_test_norm_score),
                    textcoords="offset points",
                    xytext=(6, -30 if b == 8 else 12), fontsize=8, color=BLUE)
    all_ten = E.mean_score(E.MODELS)
    ax.plot(sum(E.PASSES[m] for m in E.MODELS), all_ten, "^", color=RED, ms=8)
    ax.annotate(f"all ten models\n{all_ten:.3f}",
                (sum(E.PASSES[m] for m in E.MODELS), all_ten),
                textcoords="offset points", xytext=(-8, 10), fontsize=8,
                ha="right", color=RED)
    ax.set_xlabel("Budget: encoder forward passes per prediction (at most)")
    ax.set_ylabel("test norm_score")
    ax.set_xticks(t.budget_passes)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return _save(fig, outdir, "figure6")


# --- Figure S1 ---------------------------------------------------------------

def figure_s1(outdir: Path) -> Path:
    """Breadth-depth view of the TDC ADMET leaderboard.

    Coverage is how many of the 21 evaluable tasks an entry was submitted on;
    depth is its mean competition rank on those tasks. The strongest entries by
    rank mostly cover one or two tasks, and the entries that cover all 21 sit
    well down the rank axis. Being both broad and deep is the empty region.
    """
    tasks = E.tasks()
    per_model = {}
    for t in tasks:
        for name, rec in E.snapshot()[t]["models"].items():
            per_model.setdefault(name, []).append(
                E.leaderboard_rank(t, rec["score"])[0])
    cov = {m: len(v) for m, v in per_model.items()}
    rank = {m: float(np.mean(v)) for m, v in per_model.items()}
    full = [m for m in cov if cov[m] == len(tasks)]
    part = [m for m in cov if cov[m] < len(tasks)]
    tf_rank = float(np.mean([E.leaderboard_rank(t, E.raw_matched(E.TETRA_FUSE, t))[0]
                             for t in tasks]))

    fig, ax = plt.subplots(figsize=(10.4, 7.4))
    ax.axvline(len(tasks), color=GREY, linestyle=":", linewidth=1.1, zorder=0)
    ax.scatter([cov[m] for m in part], [rank[m] for m in part], s=110,
               color="#cccccc", edgecolor="#888888", linewidths=.8, zorder=2,
               label=f"partial-coverage leaderboard entries (n = {len(part)})")
    ax.scatter([cov[m] for m in full], [rank[m] for m in full], s=130,
               color=BLUE, edgecolor="black", linewidths=.8, zorder=3,
               label=f"full-coverage entries: all {len(tasks)} tasks (n = {len(full)})")
    ax.scatter([len(tasks)], [tf_rank], s=175, color=RED, edgecolor="black",
               linewidths=1.1, zorder=5,
               label=f"Tetra-Fuse (matched-seed): {len(tasks)} tasks, "
                     f"mean rank {tf_rank:.2f}")

    # Everything at full coverage sits on one vertical line, so the labels have
    # to be pushed apart and tied back to their points with leader lines.
    column = sorted([(rank[m], m, BLUE, 8, "normal") for m in full]
                    + [(tf_rank, "Tetra-Fuse", RED, 9.5, "bold")])
    gap = 0.62
    placed = []
    for value, name, color, size, weight in column:
        ytext = value if not placed else max(value, placed[-1] + gap)
        placed.append(ytext)
        ax.annotate(name, xy=(len(tasks), value), xytext=(len(tasks) + 0.55, ytext),
                    va="center", fontsize=size, color=color, fontweight=weight,
                    arrowprops=dict(arrowstyle="-", color=color, lw=.6,
                                    shrinkA=0, shrinkB=3,
                                    connectionstyle="arc3,rad=0"))

    # Partial-coverage entries: label the three best and anything reasonably
    # broad, alternating the offset so neighbours do not collide.
    notable = sorted(part, key=lambda x: rank[x])[:3] + [m for m in part if cov[m] >= 9]
    seen = set()
    for i, m in enumerate(notable):
        if m in seen:
            continue
        seen.add(m)
        left = cov[m] >= 9
        ax.annotate(m, (cov[m], rank[m]), textcoords="offset points",
                    xytext=(-11 if left else 12, 9 if i % 2 else -9),
                    ha="right" if left else "left", va="center", fontsize=8,
                    color="#666666",
                    arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=.6,
                                    shrinkA=0, shrinkB=3))

    ax.invert_yaxis()
    ax.set_xlim(0, len(tasks) + 3.5)
    ax.set_xticks(range(0, len(tasks) + 1, 3))
    ax.set_xlabel(f"Number of evaluable TDC tasks submitted (of {len(tasks)})")
    ax.set_ylabel("Mean TDC leaderboard rank  (1 = best; lower is better)")
    ax.legend(loc="lower right", frameon=True, framealpha=.92)
    fig.tight_layout()
    return _save(fig, outdir, "figureS1")


# --- Figure S2 ---------------------------------------------------------------

def figure_s2(outdir: Path) -> Path:
    """External Polaris ADME-Fang leaderboard standing of Tetra-Fuse."""
    board = json.loads((E.DATA / "polaris_leaderboard_full.json").read_text())
    rank = pd.read_csv(POLARIS / "polaris_official_submitted_rank.csv")
    slug_short = {r.slug.split("-")[2]: r.benchmark.split(" ")[0]
                  for _, r in rank.iterrows()}
    order = list(board)

    fig, ax = plt.subplots(figsize=(8.4, 5.0))
    for i, key in enumerate(order):
        entries = board[key]
        rs = [v for _, v in entries]
        ax.scatter(np.full(len(rs), i) + np.linspace(-.16, .16, len(rs)), rs,
                   s=26, color=GREY, alpha=.7, linewidths=0,
                   label="public submission" if i == 0 else None)
        ours = [v for n, v in entries if n == "LateFusion-k5"]
        if ours:
            ax.plot(i, ours[0], "*", ms=18, color=RED, markeredgecolor="black",
                    markeredgewidth=.6, zorder=5,
                    label="Tetra-Fuse (LateFusion-k5)" if i == 0 else None)
            pos = sorted(rs, reverse=True).index(ours[0]) + 1
            ax.annotate(f"{pos}/{len(rs)}", (i, ours[0]),
                        textcoords="offset points", xytext=(9, -2), fontsize=8,
                        color=RED)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([slug_short.get(k, k) for k in order])
    ax.set_ylabel("Pearson r on the Polaris held-out test set")
    ax.set_xlabel("ADME-Fang endpoint")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    return _save(fig, outdir, "figureS2")


# --- Figure S3 ---------------------------------------------------------------

def figure_s3(outdir: Path) -> Path:
    """Full correlation matrices among the five ensemble members.

    Predictions (left) and residuals (right), on the matched-seed track (top)
    and the seed-averaged track (bottom). Residual correlations run higher than
    prediction correlations throughout, and the seed-averaged track is higher
    still: averaging five runs removes the run-to-run noise that was making the
    members look more different than they are.
    """
    members = [m for m in E.TETRA_FUSE]
    labels = [E.LABEL[m] for m in members]
    panels = [
        ("A", "Prediction correlation", "matched-seed track",
         M.corr_overall("test", "pred")),
        ("B", "Residual (error) correlation", "matched-seed track",
         M.corr_overall("test", "resid")),
        ("C", "Prediction correlation", "seed-averaged track",
         M.corr_seed_averaged("test", "pred")),
        ("D", "Residual (error) correlation", "seed-averaged track",
         M.corr_seed_averaged("test", "resid")),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 11.6))
    fig.subplots_adjust(left=.13, right=.86, top=.93, bottom=.11,
                        wspace=.55, hspace=.70)
    k = len(members)
    off = ~np.eye(k, dtype=bool)
    for ax, (tag, what, track, cube) in zip(axes.ravel(), panels):
        sub = M._submatrix(cube, members)
        im = ax.imshow(sub, cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(k))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(k)); ax.set_yticklabels(labels, fontsize=8)
        for i in range(k):
            for j in range(k):
                ax.text(j, i, f"{sub[i, j]:.2f}", ha="center", va="center",
                        fontsize=9, color="white" if sub[i, j] > .6 else "black")
        ax.set_title(f"{tag}  {what}\n{track}", loc="left", fontsize=10,
                     fontweight="bold")
        ax.set_xlabel(f"mean |off-diag| = {np.abs(sub[off]).mean():.3f}",
                      fontsize=8.5, color="#555", labelpad=8)
    cax = fig.add_axes([0.885, 0.30, 0.018, 0.40])
    fig.colorbar(im, cax=cax, label="Pearson correlation")
    path = outdir / "figureS3.png"
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)      # no bbox_inches: the manual axes is placed
    plt.close(fig)
    return path


# --- driver ------------------------------------------------------------------

# --- Figure S4 ---------------------------------------------------------------

def figure_s4(outdir: Path, accounting: pd.DataFrame | None = None) -> Path:
    """Descriptive accounting of three ensemble scores.

    Each bar splits an ensemble score into the mean quality of its members and
    the gain observed on top of that mean. It is arithmetic, not attribution:
    the gain is a residual, so calling any part of it "the contribution of
    diversity" would be reading a cause into a subtraction. The annotations
    carry the diversity value and the two percentiles precisely because the
    bars alone would invite that reading -- the optimum scores higher than
    Tetra-Fuse while being *less* diverse.
    """
    d = S.note_score_accounting() if accounting is None else accounting
    labels = ["Tetra-Fuse\n(validation-selected)",
              "Test-label optimum\n(retrospective)",
              "Mean of the 252\nfive-member subsets"]
    quality = d.mean_member_quality.to_numpy(float)
    gain = d.test_norm_score.to_numpy(float) - quality

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    x = np.arange(len(d))
    ax.bar(x, quality, width=.56, color=BLUE, label="mean member norm_score")
    ax.bar(x, gain, width=.56, bottom=quality, color=ORANGE,
           label="observed ensemble gain")

    for i, (q, g) in enumerate(zip(quality, gain)):
        ax.text(i, q / 2, f"{q:.3f}", ha="center", va="center",
                color="white", fontsize=8.5, fontweight="bold")
        ax.text(i, q + g / 2, f"+{g:.3f}", ha="center", va="center",
                color="white", fontsize=8.5, fontweight="bold")
        ax.text(i, q + g + .012, f"{q + g:.3f}", ha="center", va="bottom",
                fontsize=9.5, fontweight="bold")
        row = d.iloc[i]
        ax.text(i, -.055,
                f"diversity {row.member_diversity:.3f}\n"
                f"quality pct {row.quality_percentile:.0f} / "
                f"diversity pct {row.diversity_percentile:.0f}",
                ha="center", va="top", fontsize=7.6, color=GREY)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.tick_params(axis="x", pad=34)
    ax.set_ylabel("test norm_score")
    ax.set_ylim(0, max(quality + gain) * 1.14)
    ax.legend(loc="upper left", frameon=False)
    ax.set_title("Mean member quality and the gain observed on top of it",
                 loc="left")
    return _save(fig, outdir, "figureS4")


def build_all(outdir: Path | None = None) -> dict:
    """Draw every figure and return {name: path}."""
    outdir = Path(outdir) if outdir else E.FIGURES
    k5 = S.k5_frame()
    frontier = S.note_pass_budget_frontier()
    accounting = S.note_score_accounting(k5)
    return {
        "figure1": figure1(outdir),
        "figure2": figure2(outdir),
        "figure3": figure3(outdir),
        "figure4": figure4(outdir, k5),
        "figure5": figure5(outdir, k5),
        "figure6": figure6(outdir, frontier),
        "figureS1": figure_s1(outdir),
        "figureS2": figure_s2(outdir),
        "figureS3": figure_s3(outdir),
        "figureS4": figure_s4(outdir, accounting),
        "toc_graphic": toc_graphic(outdir),
    }
