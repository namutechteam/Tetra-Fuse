"""Regenerate every figure and table in the paper.

    python -m repro.run_all                 # everything
    python -m repro.run_all --tables        # tables only
    python -m repro.run_all --figures       # figures only
    python -m repro.run_all --verify        # regression-test published values
    python -m repro.run_all --no-cache      # rebuild the derived panels

Outputs go to ``figures/`` and ``tables/`` at the repository root. ``tables/``
holds exactly the tables the paper prints (1-4 and S1-S5); the analyses that the
revision moved into Notes S1-S4 and Figure S4 are written to
``tables/notes_si/`` so their numbers can still be checked against a file.

The only inputs are the files in ``data/recompute_data`` and
``data/polaris_external``; nothing here needs a GPU, network access or a
trained checkpoint.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from . import engine as E
from . import panel as P


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m repro.run_all",
                                 description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", action="store_true", help="tables only")
    ap.add_argument("--figures", action="store_true", help="figures only")
    ap.add_argument("--verify", action="store_true",
                    help="only re-check the published values")
    ap.add_argument("--no-cache", action="store_true",
                    help="discard the derived panels and rebuild them")
    ap.add_argument("--outdir", type=Path, default=None,
                    help="write under this directory instead of the repo root")
    args = ap.parse_args(argv)

    if args.no_cache and P.CACHE.exists():
        shutil.rmtree(P.CACHE)
        print("cleared derived-panel cache")

    figdir = (args.outdir / "figures") if args.outdir else E.FIGURES
    tabdir = (args.outdir / "tables") if args.outdir else E.TABLES

    do_tables = args.tables or not (args.figures or args.verify)
    do_figures = args.figures or not (args.tables or args.verify)
    do_verify = args.verify or not (args.tables or args.figures)

    t0 = time.time()
    print(f"tasks: {len(E.tasks())}   base models: {len(E.MODELS)}   "
          f"subsets enumerated: {len(E.sweep())}")

    if do_tables:
        from . import tables, tables_si
        print("\nbuilding the regression panel (627 subsets x 21 tasks) ...")
        P.build()
        print("writing main-text tables ...")
        for name in tables.build_all(tabdir):
            print(f"  {tabdir / (name + '.csv')}")
        print("writing Supporting Information tables ...")
        for name in tables_si.build_all(tabdir):
            print(f"  {tabdir / (name + '.csv')}")
        from . import posthoc
        # Leave-one-out and Shapley member attributions are not printed in the
        # revision, so they belong with the other note-supporting analyses.
        print("writing the post-hoc member analyses ...")
        notedir = tabdir / "notes_si"
        for name in posthoc.build_all(notedir):
            print(f"  {notedir / (name + '.csv')}")

    if do_figures:
        from . import figures
        print("\ndrawing figures ...")
        for name, path in figures.build_all(figdir).items():
            print(f"  {path}")

    if do_verify:
        from . import verify
        print("\nchecking the published values ...")
        res = verify.run()
        if not bool(res["pass"].all()):
            print("\nSOME CHECKS FAILED")
            return 1

    print(f"\ndone in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
