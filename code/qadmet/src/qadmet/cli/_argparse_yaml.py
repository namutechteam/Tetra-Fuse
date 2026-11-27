"""argparse + YAML override merge helpers."""

from __future__ import annotations

import argparse


def add_recipe_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--recipe", required=True, help="Path to the recipe YAML to run (recipes/<kind>/<name>.yaml)",
    )
    parser.add_argument(
        "--override", "-o", action="append", default=[],
        help="Override spec fields in dot-notation (can be repeated). "
             "e.g., --override trainer.max_epochs=2 --override trainer.seeds='[0,1]'",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="Force re-run even if the artifact exists (if run_id matches, delete the directory and recreate it)",
    )


def add_runtime_args(parser: argparse.ArgumentParser) -> None:
    """DDP / infrastructure run options. Independent of the recipe (no effect on the run_id hash).

    Exposed only to the train subcommand. Example::

        qadmet train --recipe ... --devices 4 --strategy ddp
        torchrun --nproc_per_node=4 -m qadmet.cli.main train \\
            --recipe ... --devices 4 --strategy ddp
    """
    parser.add_argument(
        "--devices", type=int, default=1,
        help="Number of devices to use (default: 1). Match torchrun --nproc_per_node when using DDP.",
    )
    parser.add_argument(
        "--strategy", type=str, default=None,
        help="Lightning strategy: 'ddp' or None (default → Lightning auto). "
             "Omit for single-device training.",
    )
    parser.add_argument(
        "--num-nodes", type=int, default=1,
        help="Number of distributed nodes (default: 1).",
    )
    parser.add_argument(
        "--accelerator", type=str, default=None,
        help="'gpu' / 'cpu' / None (default → auto-detect CUDA).",
    )
    parser.add_argument(
        "--find-unused-parameters", action="store_true",
        help="DDPStrategy(find_unused_parameters=True) — safety net. Enable only when the forward path "
             "touches only some parameters per batch (usually OFF).",
    )
    parser.add_argument(
        "--no-ddp-static-graph", dest="ddp_static_graph",
        action="store_false", default=True,
        help="Disable DDPStrategy(static_graph=True). Default is True — "
             "used to avoid NCCL hangs when combined with find_unused_parameters=True. "
             "Set to False only for models whose forward path changes every iteration.",
    )
    parser.add_argument(
        "--predict-only", dest="predict_only", action="store_true",
        help="Skip fit and regenerate only predictions.parquet from the existing seed_N/best.ckpt "
             "Run in a single process (non-DDP; torchrun not needed). "
             "For recovery when a ckpt became stale due to an interrupted re-run.",
    )
