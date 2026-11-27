"""stack runner: ExperimentSpec(kind="stack") → ensemble prediction artifact.

Flow:
    1. For each name in ``spec.ensemble.bases``, load the latest train artifact's
       ``predictions.parquet`` as a ``PredictionSet`` (lineage input).
    2. Bundle the input base artifacts as ``InputRef`` and pass them to ``store.create``,
       which creates this stack artifact (manifest.inputs is recorded automatically).
    3. Inner-join on (seed, task, smiles) with ``MetaDataset.from_predictionsets``.
    4. Build the strategy instance from ``STRATEGIES`` → ``fit`` → ``predict``.
    5. Attach the split column to the long DataFrame and save it as ``predictions.parquet``.

The old ``run_stacking_v1.stack_simple_average`` is expressed equivalently by this runner with AverageStrategy and
``weights=(0.7, 0.3)``.

Why:
    Gathers the lineage of the base prediction artifacts and the stack artifact in one place in the manifest.
    The next step, the evaluate runner, takes the ``stack`` artifact as input
    and performs the leaderboard comparison on the same graph.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from qadmet.core.artifacts import Artifact, ArtifactStore, InputRef
from qadmet.core.experiment import RUNNER_REGISTRY
from qadmet.core.logging import get_logger
from qadmet.core.specs import ExperimentSpec

logger = get_logger("qadmet.runners.stack")


# ---------------------------------------------------------------------------- helpers


def _resolve_base_predictionsets(
    bases: tuple[str, ...],
    store: ArtifactStore,
    *,
    base_kind: str,
    base_run_ids: dict[str, str] | None,
):
    """Base names → (list of PredictionSet, list of InputRef).

    Args:
        bases: Tuple of train artifact names (recipe ``name``).
        store: ArtifactStore.
        base_kind: Default ``"train"``. Set ``ensemble.kwargs.base_kind`` to point at another kind
            (for example ``predict``).
        base_run_ids: Name → run_id mapping. An explicitly listed base uses that run instead of the latest.

    Raises:
        FileNotFoundError: If any base lacks its artifact or predictions.parquet.
    """
    from qadmet.ensembles.prediction_set import PredictionSet

    pred_sets = []
    inputs: list[InputRef] = []
    for name in bases:
        run_id = (base_run_ids or {}).get(name)
        ps = PredictionSet.from_artifact(name, store, run_id=run_id, kind=base_kind)
        if ps.artifact is None:  # pragma: no cover  — from_artifact always fills this.
            raise RuntimeError(f"PredictionSet has no artifact: {name!r}")
        pred_sets.append(ps)
        inputs.append(
            InputRef(kind=ps.artifact.kind, name=ps.artifact.name, run_id=ps.artifact.run_id)
        )
    return pred_sets, inputs


# ---------------------------------------------------------------------------- runner


@RUNNER_REGISTRY.register("stack")
def run_stack(*, spec: ExperimentSpec, store: ArtifactStore, repo_root: Path) -> Artifact:
    """Run one stack recipe and return the artifact.

    Outputs (relative to artifact.data_dir):
        - ``predictions.parquet``: ``[seed, task, split, smiles, y_true, y_pred]`` long.
          Default ``split="test"``. Other splits can be set via ``ensemble.kwargs.split``.
        - ``manifest.yaml`` (artifact root): base artifacts (kind/name/run_id) recorded in inputs,
          and the base count, strategy, and split metadata stored in metrics.

    Fit/predict separation:
        If ``ensemble.kwargs.fit_split`` is set, ``strategy.fit`` runs first on a separate MetaDataset (for that split),
        then ``predict`` is called on the ``split`` MetaDataset.
        As in ``InverseVarianceStrategy``, which is fit on validation residuals and applied to test, this is the standard use case.
        If ``fit_split`` is not set, a single MetaDataset is used for both fit and predict
        (compatible with the old ``AverageStrategy``).

    Args:
        spec: ExperimentSpec(kind="stack"); ensemble is required.
        store: ArtifactStore.
        repo_root: Repository root, used to extract git info and environment metadata.

    Returns:
        The created stack Artifact.
    """
    spec.validate()
    if spec.ensemble is None:
        raise ValueError("stack recipe requires an ensemble section.")
    if not spec.ensemble.bases:
        raise ValueError("ensemble.bases is empty; specify the base(s) to combine.")

    # Import the ensembles package; this triggers STRATEGIES/META_MODELS registration.
    import qadmet.ensembles  # noqa: F401
    from qadmet.ensembles.meta_dataset import MetaDataset
    from qadmet.ensembles.registry import STRATEGIES

    kwargs_raw: dict[str, Any] = dict(spec.ensemble.kwargs)
    # Runner meta options are extracted from kwargs and not passed to the strategy constructor.
    split: str = str(kwargs_raw.pop("split", "test"))
    fit_split_raw = kwargs_raw.pop("fit_split", None)
    fit_split: str | None = None if fit_split_raw is None else str(fit_split_raw)
    base_kind: str = str(kwargs_raw.pop("base_kind", "train"))
    base_run_ids: dict[str, str] | None = kwargs_raw.pop("base_run_ids", None)
    if base_run_ids is not None and not isinstance(base_run_ids, dict):
        raise TypeError(
            f"ensemble.kwargs.base_run_ids must be a dict: {type(base_run_ids)}"
        )

    # Derive task types: kwargs.task_set (TASK_SETS lookup) → kwargs.task_types (explicit dict).
    # Both are merged and passed to the strategy constructor as task_types (if absent, the strategy uses its default).
    task_set_name = kwargs_raw.pop("task_set", None)
    task_types_explicit = kwargs_raw.pop("task_types", None)
    if task_types_explicit is not None and not isinstance(task_types_explicit, dict):
        raise TypeError(
            f"ensemble.kwargs.task_types must be a dict: {type(task_types_explicit)}"
        )
    resolved_task_types: dict[str, str] = {}
    if task_set_name is not None:
        from qadmet.tasks import TASK_SETS

        task_set = TASK_SETS.get(str(task_set_name))
        resolved_task_types.update(
            {t: tt for t, tt in zip(task_set.tasks, task_set.task_types())}
        )
    if task_types_explicit:
        resolved_task_types.update({str(k): str(v) for k, v in task_types_explicit.items()})

    # Pass spec.ensemble.meta_model to the strategy as the meta_model_family argument
    # (currently only OOFXGBoostStrategy supports it; HybridBlend etc. will follow the same pattern later).
    if spec.ensemble.meta_model is not None:
        kwargs_raw.setdefault("meta_model_family", spec.ensemble.meta_model)
    if resolved_task_types:
        kwargs_raw.setdefault("task_types", resolved_task_types)

    pred_sets, inputs = _resolve_base_predictionsets(
        spec.ensemble.bases,
        store,
        base_kind=base_kind,
        base_run_ids=base_run_ids,
    )
    logger.info(
        "stack base resolved",
        extra={
            "payload": {
                "bases": list(spec.ensemble.bases),
                "base_kind": base_kind,
                "split": split,
                "n_runs": len(pred_sets),
            }
        },
    )

    artifact = store.create(spec, repo_root=repo_root, inputs=inputs)

    meta = MetaDataset.from_predictionsets(pred_sets, split=split)
    strategy = STRATEGIES.build_with_kwargs(spec.ensemble.strategy, **kwargs_raw)
    if fit_split is not None and fit_split != split:
        fit_meta = MetaDataset.from_predictionsets(pred_sets, split=fit_split)
        strategy.fit(fit_meta)
    else:
        strategy.fit(meta)
    pred_df = strategy.predict(meta)

    # Insert the split column at the same position as in the base train runner schema.
    if "split" in pred_df.columns:
        pred_df = pred_df.drop(columns=["split"])
    pred_df.insert(2, "split", split)
    pred_df = pred_df[["seed", "task", "split", "smiles", "y_true", "y_pred"]]

    out_pq = artifact.data_dir / "predictions.parquet"
    pred_df.to_parquet(out_pq, index=False)
    store.register_output(artifact, "predictions.parquet")

    store.set_metrics(
        artifact,
        {
            "n_bases": len(spec.ensemble.bases),
            "bases": list(spec.ensemble.bases),
            "strategy": spec.ensemble.strategy,
            "split": split,
            "fit_split": fit_split,
            "n_predictions": int(len(pred_df)),
        },
    )
    return artifact
