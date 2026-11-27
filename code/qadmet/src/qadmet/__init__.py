"""qadmet - a research platform for multi-task learning on TDC ADMET.

Core concepts:
- ExperimentSpec: one experiment expressed as the sum of orthogonally
  decomposed dataclasses (specs).
- Recipe: a single YAML file deserialized into an ExperimentSpec.
- Registry: backbone/fusion/head/loss/strategy/feature builders registered
  through decorators.
- Artifact + Lineage: every output ships with a manifest.yaml (recipe + input
  hashes + git SHA).
- Runner: spec -> execution -> artifact.

See docs/ARCHITECTURE.md for the full design.
"""

__version__ = "0.1.0"
