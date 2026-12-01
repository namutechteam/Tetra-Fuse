# A Quality-Diversity Opposition Bounds Multi-Encoder Ensembles for ADMET Property Prediction

Code, data and weights for the paper *"A Quality-Diversity Opposition Bounds
Multi-Encoder Ensembles for ADMET Property Prediction."*

The paper crosses four molecular encoders (CheMeleon, GraphMVP, MoLFormer, D-MPNN)
with two learning paradigms and adds the feature-level fusion model MAP in both its
STL and MTL forms, giving 10 base models, and evaluates **all 1,023 of their subsets**
on 21 TDC ADMET tasks. Its subject is the two terms of the Krogh-Vedelsby
decomposition: in this setting mean member quality and member diversity move strongly
in opposite directions (base-model r = -0.95, five-member combinations r = -0.91), so
diversity cannot be bought without paying for it in quality. The five-member ensemble
selected on validation alone (**Tetra-Fuse**, 7 encoder forward passes per prediction)
is also validated on the Polaris ADME-Fang benchmark, where it was submitted as
`LateFusion-k5`.

---

## Which axis do you want?

This release serves two different needs, and they share almost nothing in terms of
setup cost. Pick one:

| | **Axis A — reproduce the paper** | **Axis B — predict new molecules** |
|---|---|---|
| Question | "Do the figures and tables come out of the data?" | "What does Tetra-Fuse say about *my* compound?" |
| Needs a GPU | no | no (faster with one) |
| Needs network | no | first run only (MoLFormer download) |
| Extra download | none — inputs are in `data/` | 12 GB of weights + 47 MB of backbones |
| Entry point | `reproduce.sh`, or `python -m repro.run_all` | `qadmet predict` / `code/predict_smiles.py` |
| Runtime | about 9 minutes, then 3 | seconds per molecule per endpoint |
| Read next | [Axis A](#axis-a--reproduce-the-papers-figures-and-tables) | [Axis B](#axis-b--predict-new-molecules) |

Axis A works from frozen per-seed predictions, so it never touches a model. Axis B
loads the actual trained weights. A third, heavier path — retraining the models from
scratch on a GPU — is documented separately in [`code/TRAINING.md`](code/TRAINING.md).

---

## Axis A — reproduce the paper's figures and tables

No GPU, no network, no model weights. Every figure and table is recomputed from the
raw per-seed model predictions and leaderboard entries in `data/recompute_data/` —
there are no hard-coded summary numbers.

```bash
pip install -r requirements.txt     # numpy, pandas, scipy, scikit-learn, statsmodels, matplotlib, pyarrow
bash reproduce.sh                   # one command, writes figures/ and tables/
```

`reproduce.sh` detects which ingredients are already present and runs only the stages
still needed. Since the shipped `data/recompute_data/` already contains the 10
prediction parquets, the leaderboards, and `all1023.csv`, it skips training and the
subset sweep and goes straight to the figures and tables — no GPU, no network.
The first run takes about 7 minutes, most of it spent deriving the regression
panel and the 252 five-member combinations; these are cached under
`code/repro/_cache/`, so later runs take about 2 to 3 minutes. `bash reproduce.sh -h`
lists the flags for forcing a stage
(`--figures-only`, `--sweep`, `--train`).

Or drive the package directly:

```bash
cd code
python -m repro.run_all              # everything: 9 figures, 29 tables
python -m repro.run_all --tables     # tables only
python -m repro.run_all --figures    # figures only
python -m repro.run_all --verify     # only re-check the published values (13 s, or 6 min cold)
python -m repro.run_all --no-cache   # discard the derived panels and rebuild them
```

### How it is organised

Everything derives from `data/recompute_data/`; there are no hard-coded summary
numbers. The three scoring conventions the paper depends on live in one place and are
documented where they are defined, because getting any of them wrong silently changes
the published values:

| Module | What it owns |
|---|---|
| `repro/engine.py` | `norm_score` (fraction of archived leaderboard entries **strictly** beaten; ties do not count), the matched-seed and seed-averaged tracks, the per-molecule prediction table, the 1,023-subset sweep |
| `repro/measures.py` | diversity (dimensionless, `1 − mean pairwise correlation`, matrices averaged **arithmetically** over the 21 × 5 cells), distinctiveness, mean member quality, and ambiguity (in norm_score units) — diversity and ambiguity are kept strictly apart |
| `repro/panel.py` | the 627 × 21 = 13,167-row regression panel and the Table 2 specifications, with task-clustered standard errors |
| `repro/contrasts.py` | the eleven matched-size controlled comparisons, both replication axes, and `verify_selection()`, which re-derives every validation-selected baseline from validation data |
| `repro/tables.py`, `repro/tables_si.py` | Tables 1–4 and S1–S5, plus the analyses that Notes S1–S4 and Figure S4 quote |
| `repro/figures.py` | Figures 1–6, S1–S4, and the table-of-contents graphic |
| `repro/posthoc.py` | post-hoc member analyses not printed in the revision: leave-one-out, exact Shapley over all 32 coalitions, and validation-to-test rank reliability over all 1,023 subsets |
| `repro/verify.py` | 64 regression checks of the values printed in the paper |
| `repro/assets/` | the items that are a reading or a drawing rather than a computation: the Table S5 settings, the source-dataset sizes and task provenance, the Polaris endpoint metadata, the dropped positioning table of the earlier draft, and the Figure 1 and TOC artwork |

`--verify` is the quickest way to confirm a clone is sound. It recomputes 64 published
values — the base-model scores and distinctiveness of Table 1, Tetra-Fuse at 0.854 and
the all-ten ensemble at 0.837, every coefficient in Table 2, all five rows of Table 3,
the quality–diversity correlations of Section 2.3 including the exclusion checks, the
stopping increments of Table S3, the percentiles and score accounting behind Figure S4,
the nested R² and both diversity measures of Note S4, the Polaris mean r, and all eleven
Δ values of Table S2 — and prints each against the number in the paper.

Four published values are not recomputed exactly; `verification/reproduction_notes.md`
lists them and says why. None of them changes a conclusion.

### What gets produced

| Output | What it shows |
|---|---|
| Figure 1 | Study design (schematic; shipped as an asset) |
| Figure 2 | No single model dominates all tasks: 21 × 10 heatmap by mechanism group, per-task wins, and STL vs MTL by task |
| Figure 3 | The eleven matched-size comparisons, with the endpoint bootstrap and the five training runs side by side |
| Figure 4 | The opposition: distinctiveness vs quality for the 10 base models (r = −0.95) and quality vs diversity for the 252 five-member combinations (r = −0.91) |
| Figure 5 | Where the score comes from: test score split into mean member quality and ambiguity for three configurations |
| Figure 6 | Deployable frontier vs inference budget, against the test-label upper bound |
| Figures S1–S4 | TDC leaderboard breadth vs depth (S1), Polaris standing (S2), full 5 × 5 correlation matrices for predictions and residuals on both tracks (S3), descriptive score accounting for three configurations (S4) |
| Tables 1–4 | The ten candidate models with their distinctiveness (1); the regression specifications (2); the quality–diversity relationships on validation and test (3); Polaris external evaluation after retraining (4) |
| Tables S1–S5 | Per-task results for the ten base models and Tetra-Fuse, 21 × 11 rows (S1); the eleven design comparisons in full (S2); the ensemble-size sweep and stopping rule (S3); Tetra-Fuse against single models, the per-task oracle and the same-encoder controls, 12 rows (S4); model settings and training conditions (S5) |

`tables/` holds exactly what the paper prints: `table1.csv`–`table4.csv` and
`tableS1.csv`–`tableS5.csv`, one CSV per table, with numbers at full precision rather
than the manuscript's rounding. Figures land in `figures/` as 300-dpi PNG.

The revision folded fourteen SI tables into five and moved the rest into Notes S1–S4 and
Figure S4. Those analyses still run, and their output goes to `tables/notes_si/` — the
pass-budget frontier, the design-factor fits, the score accounting behind Figure S4, the
two diversity measures, the λ sweep, the per-endpoint diversity coefficients, the
exclusion correlations, and the post-hoc member analyses. A number quoted inside a Note
can therefore still be checked against a file.

---

## Axis B — predict new molecules

Loads the actual trained weights and runs the k=5 ensemble on arbitrary SMILES.

**Setup** (once): follow [`weights/README.md`](weights/README.md). Two things are
needed, because they carry different licences — the fine-tuned PEFT weights we
release (12 GB, on Zenodo: [10.5281/zenodo.21802319](https://doi.org/10.5281/zenodo.21802319))
and the three pretrained backbones, which you download
from their original authors (CheMeleon 34 MB, GraphMVP 13 MB, MoLFormer fetched
automatically from Hugging Face).

```bash
qadmet predict --smiles "CCO" "CC(=O)Oc1ccccc1C(=O)O"
qadmet predict --input molecules.csv --output predictions.csv --device cuda
python code/predict_smiles.py --input molecules.csv     # same thing, no install needed
```

Output is one row per (molecule, endpoint):

```
smiles,task,task_type,tetrafuse,mtl_dmpnn,mtl_molformer,stl_chemeleon,stl_graphmvp,stl_map
CCO,Caco2_Wang,regression,-4.4715,-4.1637,-4.6159,-4.5362,-4.3084,-4.7334
```

`tetrafuse` is the k=5 uniform-mean ensemble — the model the paper reports. The five
member columns give each member's own seed-averaged prediction, so a surprising
ensemble value can be traced to the member behind it. Regression endpoints come back
in their original units (the target scaler and any `log1p` are inverted);
classification endpoints are probabilities.

All 22 TDC endpoints are predicted by default. `Bioavailability_Ma` is included
because the multitask members were trained on it, but it is excluded from every
benchmark result in the paper (its leaderboard ranking is unreliable).

### Is it really the published model?

Verified, not assumed. `code/verify_inference.py` rebuilds each member from the
released weights, predicts the TDC test split, and compares against the same
prediction parquets axis A consumes:

- four of five members agree to floating-point tolerance (≤1.2e-05)
- the **k=5 ensemble matches at 3 decimal places on every endpoint checked**
- MAP·STL carries a small documented residual (~1% of each endpoint's range)

This check caught two silent bugs that would otherwise have shipped — a
checkpoint-selection ambiguity and a fusion-temperature value absent from
`state_dict`. Both are written up, with the evidence, in
[`verification/inference_parity.md`](verification/inference_parity.md).

---

## Package layout

```
release/
├── README.md                     ← this file
├── reproduce.sh                  ← AXIS A: one-command driver (auto-detects what to skip)
├── CITATION.cff                  ← citation metadata
├── requirements.txt              ← minimal deps for axis A
├── environment.yml               ← conda env for axis A
├── LICENSE                       ← Apache-2.0
│
├── data/                         ← AXIS A inputs (see DATA_MANIFEST.md)
│   ├── recompute_data/           ← the only source axis A reads:
│   │   ├── predictions/{model}.parquet   10 models; seed,task,split,smiles,y_true,y_pred
│   │   ├── leaderboards/{model}.csv      10 models; dataset,metric,ours,ours_std,rank,n_total,Top,Top_model
│   │   ├── all1023.csv                   1,023-subset uniform-mean sweep (code/make_all1023.py regenerates it)
│   │   ├── ALL1023_GUIDE.md              what all1023.csv contains and how to regenerate it
│   │   ├── tdc_leaderboard_snapshot.json, task_registry.json, task_metadata.json
│   │   └── polaris_leaderboard_full.json Polaris public submissions (Figure S1/S2 input)
│   └── polaris_external/         ← Polaris per-endpoint scores and ranks (Table 4 input)
├── figures/                      ← AXIS A output: figure1-6.png, figureS1-S4.png, toc_graphic.png (300 dpi)
├── tables/                       ← AXIS A output: table1-4.csv, tableS1-S5.csv (what the paper prints)
│   └── notes_si/                 ← the analyses Notes S1-S4 and Figure S4 quote
│
├── weights/                      ← AXIS B: released PEFT weights (see its README.md)
│   ├── README.md                 ← backbone downloads + directory layout + scalers
│   ├── weights_manifest.csv      ← 340 files with sha256   ┐ tracked in git, so the
│   ├── target_scalers.json       ← regression scalers      │ layout and checksums are
│   ├── checkpoint_map.json       ← checkpoint provenance   ┘ readable from a clone
│   └── tetrafuse/<member>/<task>/seed_<n>/peft.pt   ← 12 GB, from Zenodo (gitignored)
├── verification/                 ← AXIS B parity report, plus reproduction_notes.md
│
└── code/
    ├── TRAINING.md               ← retraining from scratch (GPU): weights, splits, pipeline
    ├── predict_smiles.py         ← axis B standalone predictor
    ├── verify_inference.py       ← axis B parity check
    ├── export_weights.py         ← rebuild weights/ from training checkpoints
    ├── export_scalers.py         ← rebuild target_scalers.json
    ├── select_checkpoints.py     ← resolve ambiguous checkpoints by measurement
    ├── audit_recipes.py          ← check shipped recipes against what was trained
    ├── repro/                    ← AXIS A: the reproduction package (python -m repro.run_all)
    │   ├── engine.py             ← norm_score, the two scoring tracks, predictions, 1,023-subset sweep
    │   ├── measures.py           ← diversity, distinctiveness, quality, ambiguity
    │   ├── panel.py              ← the 13,167-row regression panel and the Table 2 specifications
    │   ├── contrasts.py          ← the eleven matched-size controlled comparisons
    │   ├── tables.py tables_si.py← Tables 1-4 and S1-S5, plus the note-supporting analyses
    │   ├── figures.py            ← Figures 1-6, S1-S4, and the TOC graphic
    │   ├── posthoc.py            ← leave-one-out, Shapley, validation-to-test reliability (not printed)
    │   ├── verify.py             ← 64 regression checks against the published values
    │   ├── run_all.py            ← the driver
    │   ├── assets/               ← editorial inputs + the Figure 1 and TOC artwork
    │   └── _cache/               ← derived panels, rebuilt by --no-cache (gitignored)
    ├── make_all1023.py           ← regenerate all1023.csv from the prediction parquets
    ├── make_tdc_submission.py    ← build TDC leaderboard submission scores
    ├── tdc_submission/           ← the resulting scores (21 benchmarks, evaluate_many format)
    ├── qadmet/                   ← the training/evaluation/inference engine
    │   ├── src/qadmet/           ← core, datasets, features, modules/backbones, ensembles,
    │   │                            evaluation, precompute, runners, tasks, training,
    │   │                            inference (axis B), cli
    │   ├── recipes/              ← 38 recipe YAMLs: train/ 15 (TDC-22: 5 MTL + 5 STL;
    │   │                            Polaris: 5), evaluate/ 10, _base/ 9, groupings/ 2, precompute/ 2
    │   └── pyproject.toml        ← CLI entry point qadmet.cli.main
    ├── polaris_fang_run_all.sh   ← end-to-end training run order
    └── data_polaris_adme_fang/   ← raw Polaris ADME-Fang CSVs (train/val + test) + summary
```

## Data sources

- **TDC** — Therapeutics Data Commons (<https://tdcommons.ai>), ADMET benchmark group.
  The 22 splits are downloaded at runtime by the `tdc` package, deterministically per seed.
- **Polaris ADME-Fang** — Biogen ADME-Fang benchmark on the Polaris Hub
  (<https://polarishub.io>), benchmarks `polaris/adme-fang-{hclint,rclint,perm,solu,hppb,rppb}-1`.
  Our ensemble was submitted as `LateFusion-k5`. Test labels are withheld by the Hub,
  so those scores come from Hub-side evaluation.

## License

Apache-2.0 (see `LICENSE`), including the `qadmet` engine under `code/qadmet/`. The
pretrained backbones are **not** covered by it — they are redistributed by their own
authors under their own terms, which is why axis B asks you to download them directly.

## Notes

- `data/` holds no model weights. Axis A needs none; axis B gets them from
  `weights/README.md`; retraining is covered by `code/TRAINING.md`.
- `rdkit2d`, `xtb`, and `unimol2` descriptor/embedding files are **not** required —
  none of the 10 paper models use them. The two joint-fusion MAP models use only the
  CheMeleon graph, MoLFormer tokens, and a GraphMVP encoder built on the fly from SMILES.
- The shipped training recipes are checked against the recipe each released run
  actually recorded (`code/audit_recipes.py`), so retraining from this repository
  reproduces the published configuration rather than a drifted one.
