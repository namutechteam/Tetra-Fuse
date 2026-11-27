# qadmet

A research platform for multi-task learning on TDC ADMET. **Recipe (YAML) → Spec → Runner → Artifact** declares "which experiment to run" separately from the code. Backbone / fusion / head / loss / strategy / feature builder / calibrator are all registry-based: a new modality, loss, or strategy is registered with one file plus one decorator line.

This directory is the core training and evaluation engine released with the paper (*When and Why to Fuse Molecular Representations for ADMET Prediction*). The recipes and execution order that reproduce the paper's 10 TDC base models and 5 Polaris ensemble members are summarized in [`../TRAINING.md`](../TRAINING.md).

> **This engine is not needed to reproduce figures and tables.** Figures and tables are reproduced from the precomputed predictions and leaderboards alone (`../../data/recompute_data/`), by the `repro` package in `../repro/` (`python -m repro.run_all`), without GPU or network access. Use this engine to retrain from scratch and regenerate those predictions and leaderboards.

## Installation

```bash
conda activate admet-mtl   # environment with the heavy dependencies (torch/lightning/chemprop/transformers/rdkit/tdc) installed
cd code/qadmet
pip install -e .           # register the qadmet CLI (entry point: qadmet.cli.main:main)
```

The `[project] dependencies` in `pyproject.toml` are minimal (`pyyaml` / `numpy` / `pandas`).
Heavy dependencies such as torch / lightning / chemprop / transformers / peft / rdkit / tdc are provided by the conda env (`admet-mtl`). For details of the reproduction environment, see [`../TRAINING.md`](../TRAINING.md).

## CLI

| Subcommand | Role |
|---|---|
| `qadmet precompute --recipe <yaml>` | Precompute feature parquets (e.g., MoLFormer token embeddings). |
| `qadmet train --recipe <yaml>` | MTL / STL training. Right after training, predictions for both the val and test splits are saved to `predictions.parquet`. |
| `qadmet evaluate --recipe <yaml>` | 7-column metric table (`dataset,metric,ours,ours_std,rank,n_total,Top,Top_model`) plus leaderboard ranks → `leaderboard.csv`. |
| `qadmet recipe validate <path...>` | Validate recipe YAML schemas. |
| `qadmet artifacts list [--kind <kind>]` | List saved artifacts. |
| `qadmet lineage show <kind> <name>` | Artifact dependency graph (graphviz dot). |

There is no separate `predict` subcommand. The train runner writes `predictions.parquet` for both val and test immediately after training, so that output is the PredictionSet.

Basic workflow (paper reproduction; see [`../TRAINING.md`](../TRAINING.md) for the full order):

```bash
# 1) precompute (MoLFormer backbone only, once)
qadmet precompute --recipe recipes/precompute/molformer_tokens.yaml

# 2) train (e.g., the D-MPNN MTL base model)
qadmet train --recipe recipes/train/mtl_dmpnn_robust_causal6_kendall_epoch100.yaml

# 3) evaluate → leaderboard.csv (e.g., the model above)
qadmet evaluate --recipe recipes/evaluate/leaderboard_mtl_dmpnn_epoch100_s01234.yaml
```

CLI override (dot notation, repeatable):

```bash
qadmet train --recipe recipes/train/mtl_dmpnn_robust_causal6_kendall_epoch100.yaml \
    --override trainer.max_epochs=2 --override trainer.seeds='[0]'
```

`--force` deletes and regenerates the existing artifact directory for the same run_id (= `sha1(recipe + git_sha)[:12]`).

## Directory

| Path | Description |
|---|---|
| [src/qadmet/](src/qadmet/) | Main package. core (registry/spec/recipe/artifact/lineage/runner) + tasks/datasets/features/modules/training/ensembles/evaluation/runners/cli. |
| [recipes/](recipes/) | Paper reproduction recipes (38). One directory per kind, plus the composable base in [`_base/`](recipes/_base/). |
| `LICENSE` | Apache-2.0. |

`artifacts/`, `data/`, `checkpoints*/`, `lightning_logs/`, `logs/` are created at run time and are not included in the release.

## Recipes (38, paper reproduction set)

| kind | Count | Contents |
|---|---|---|
| `train/` | 15 | 10 TDC-22 base models (5 MTL + 5 STL) + 5 Polaris ensemble members. |
| `evaluate/` | 10 | Recipes that generate leaderboard.csv for the 10 TDC-22 models. |
| `_base/` | 9 | Dataset / model / loss / trainer fragments included via `!include` by the retained recipes. |
| `groupings/` | 2 | `tdc_admet_22_causal6` (MTL 6-group) + `tdc_admet_22` (STL 22-task TaskSet registration). |
| `precompute/` | 2 | MoLFormer token embeddings (TDC / Polaris). |

For the exact train / evaluate recipe filename mapping of each model, see the table in [`../TRAINING.md`](../TRAINING.md).
The 5 Polaris models are scored by the Polaris Hub, so they have no `evaluate/` recipes.

## Recipe validation

```bash
qadmet recipe validate recipes/train/*.yaml recipes/evaluate/*.yaml \
                       recipes/precompute/*.yaml
```

## MoLFormer HuggingFace revision pin

`ibm/MoLFormer-XL-both-10pct` uses custom modelling code (`trust_remote_code=True`), and later hub commits require functions missing from transformers 4.57.x, which raise `ImportError`. The backbone pins a working revision (`MOLFORMER_REVISION` in `src/qadmet/modules/backbones/molformer_lora.py`). Keep this pin to reproduce the results.
