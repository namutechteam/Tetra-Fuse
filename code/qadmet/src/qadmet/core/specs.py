"""ExperimentSpec and its nested *Spec dataclasses.

Design principles:
- One responsibility per spec. backbone / fusion / head / loss / trainer / ensemble are decomposed orthogonally.
- Frozen dataclasses and immutable containers → suited to recipe hashing, caching and lineage.
- recipe (YAML) ↔ spec conversion is handled by ``qadmet.core.recipe``. This module contains pure data definitions.

Validation responsibilities:
- ``__post_init__`` checks only self-consistency (types, ranges).
- Cross-domain consistency (e.g., model is required when kind=train) is checked in ``ExperimentSpec.validate()``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from types import MappingProxyType
from typing import Any, Mapping

# ---------------------------------------------------------------------------- utilities


def _freeze_kwargs(value: Any) -> Mapping[str, Any]:
    """Normalize kwargs to a frozen mapping (to protect the frozen dataclass)."""
    if value is None:
        return MappingProxyType({})
    if isinstance(value, MappingProxyType):
        return value
    if isinstance(value, dict):
        return MappingProxyType(dict(value))
    raise TypeError(f"kwargs must be a dict or None: {type(value)}")


def _freeze_tuple(value: Any) -> tuple:
    if value is None:
        return ()
    if isinstance(value, tuple):
        return value
    if isinstance(value, (list, set)):
        return tuple(value)
    raise TypeError(f"tuple/list required: {type(value)}")


# ---------------------------------------------------------------------------- modality/model


@dataclass(frozen=True)
class DatasetSpec:
    """Dataset spec used for training and evaluation."""

    name: str  # registry key (e.g., "tdc_admet_22")
    split: str = "scaffold_5seed"
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    # Temporarily overrides the routing group instead of TaskSet.initial_grouping (for group search).
    # {group_name: [task, ...]} — if None, the TaskSet default grouping is used.
    # CLI example: -o dataset.grouping_override='{"clf": ["HIA_Hou", ...], "reg": [...]}'
    grouping_override: Mapping[str, tuple[str, ...]] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "seeds", _freeze_tuple(self.seeds))
        object.__setattr__(self, "kwargs", _freeze_kwargs(self.kwargs))
        if self.grouping_override is not None:
            frozen = MappingProxyType(
                {str(g): tuple(ts) for g, ts in self.grouping_override.items()}
            )
            object.__setattr__(self, "grouping_override", frozen)


@dataclass(frozen=True)
class FeatureSpec:
    """Feature combination used for training (per-modality builder keys)."""

    graph: str | None = None  # e.g., "dmpnn"
    descriptors: tuple[str, ...] = ()  # e.g., ("rdkit2d", "xtb")
    embeddings: tuple[str, ...] = ()  # e.g., ("molformer", "unimol2")
    missing_policy: str = "mask_token"  # MissingPolicy registry key

    def __post_init__(self) -> None:
        object.__setattr__(self, "descriptors", _freeze_tuple(self.descriptors))
        object.__setattr__(self, "embeddings", _freeze_tuple(self.embeddings))


@dataclass(frozen=True)
class BackboneSpec:
    """nn module backbone spec (registry key + constructor kwargs).

    Attributes:
        consumes: modality keys this backbone reads.
            In multi-backbone training, e.g., when LoRA-MoLFormer consumes the ``molformer_tokens`` modality
            as token input. If empty, the fusion modality stack
            is not split, and the backbone input adapter uses only the top-level batch keys.
            Keys listed here are excluded from the fusion modality inputs and are passed to the backbone adapter as
            ``batch['__consumed__']``.
    """

    type: str
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    consumes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "kwargs", _freeze_kwargs(self.kwargs))
        object.__setattr__(self, "consumes", _freeze_tuple(self.consumes))


@dataclass(frozen=True)
class FusionSpec:
    """Modality fusion spec.

    Attributes:
        entropy_weight: strength of the alpha entropy regularization. Default 0.0 (unused).
            If > 0, loss -= entropy_weight * H(alpha), encouraging modality diversity.

    Note:
        ``fallback`` is the replacement key used when the primary fusion fails, e.g., due to alpha-collapse.
    """

    type: str
    fallback: str | None = None
    entropy_weight: float = 0.0
    gate_kl_weight: float = 0.0
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kwargs", _freeze_kwargs(self.kwargs))


@dataclass(frozen=True)
class HeadSpec:
    """Task head spec (per-task or grouped)."""

    type: str = "linear"
    routing: str | None = None  # "taskset_grouping" | None (legacy alias: "admet_7_group")
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kwargs", _freeze_kwargs(self.kwargs))


@dataclass(frozen=True)
class LossSpec:
    """Training loss spec.

    Why:
        Classification and regression losses can be registered separately from the task weighting strategy.
        Alternatives such as GradNorm, besides Kendall uncertainty, can be swapped in via the task_weighting key.
    """

    type: str  # "mixed_task_uncertainty" | "single_task"
    classification: str = "bce_with_logits"
    regression: str = "masked_mae"
    task_weighting: str | None = "kendall_uncertainty"
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "kwargs", _freeze_kwargs(self.kwargs))


@dataclass(frozen=True)
class AuxLossSpec:
    """Per-modality aux loss spec (diagnoses each backbone's standalone learning ability, plus regularization).

    Each backbone's pre-fusion output H_i gets its own head and loss instance, to directly measure
    whether "this modality alone can solve the 22 tasks."

        L_total = L_main + weight * Σ_i L_aux_i

    Each aux loss has its own ``log_vars`` (Kendall σ), so per-modality calibration
    is independent of the main loss. Diagnostic signals:
        - If aux_loss/i gets small, the task signal is alive in modality i's backbone output
        - If aux_loss/i plateaus at a high value → problem in modality i's backbone (or its LoRA hyperparameters)

    Attributes:
        weight: λ_aux (>=0). 0 means no effect.
        head_type: only "linear" is supported (Linear(D_i, n_tasks)) — simplified for diagnostics.
        loss_type: LOSSES key for the aux loss. If None, the main loss_spec.type is reused.
        head_kwargs: extra arguments per head_type (currently unused for linear).
    """

    weight: float = 0.0
    head_type: str = "linear"
    loss_type: str | None = None
    head_kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "head_kwargs", _freeze_kwargs(self.head_kwargs))
        if self.weight < 0:
            raise ValueError(f"aux_loss.weight >= 0 required: {self.weight}")


@dataclass(frozen=True)
class ModelSpec:
    """One model: primary backbone (+ optional extras + fusion) + head.

    Attributes:
        backbone: main trainable trunk. Single-backbone training uses only this one.
        extra_backbones: additional trainable trunks (legacy phase1.4a — D-MPNN +
            LoRA-MoLFormer joint training pattern). Their outputs go into fusion in order after the primary output.
            If an entry's ``consumes`` is non-empty, the corresponding
            modality keys are excluded from the fusion modality stack.
        fusion: operates on K=1+len(extra_backbones)+(number of non-consumed modalities) inputs.
            If extra_backbones are present, fusion is effectively required (≥ 2 inputs).
        head: per-task or grouped head.
        aux_loss: per-modality aux loss spec. None disables it (default).
    """

    type: str  # "multitask" | "singletask"
    backbone: BackboneSpec
    fusion: FusionSpec | None = None
    head: HeadSpec = field(default_factory=lambda: HeadSpec(type="linear"))
    extra_backbones: tuple[BackboneSpec, ...] = ()
    aux_loss: AuxLossSpec | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "extra_backbones", _freeze_tuple(self.extra_backbones))
        if self.extra_backbones and self.fusion is None:
            raise ValueError(
                "FusionSpec is required when extra_backbones are present — the primary + extras "
                "outputs must be combined by a fusion module, so specify one."
            )

    @property
    def all_backbones(self) -> tuple[BackboneSpec, ...]:
        """Combined tuple of primary + extras (for building the LitModule)."""
        return (self.backbone, *self.extra_backbones)


@dataclass(frozen=True)
class TrainerSpec:
    """Training loop hyperparameters."""

    seeds: tuple[int, ...] = (1, 2, 3, 4, 5)
    max_epochs: int = 100
    patience: int = 20
    precision: str = "32-true"
    early_stopping: bool = True
    batch_size: int = 64
    lr: float = 1e-3  # max_lr of the Noam schedule.
    init_lr: float = 1e-4  # Noam warmup starting lr.
    final_lr: float = 1e-4  # Noam cooldown ending lr.
    warmup_epochs: int = 2  # number of Noam warmup epochs.
    lr_lora: float | None = None  # if not None, a separate lr is applied to "lora_" parameters (head/fusion use lr).
    lr_fusion: float | None = None  # if not None, a separate lr is applied to fusion module parameters (slows the gate so backbones have time to catch up).
    num_workers: int = 4  # DataLoader worker count. 0 means synchronous loading in the main process (useful for smoke tests).
    head_warmup_epochs: int = 0  # head parameters are frozen while epoch < this (gate-first warmup).
    predict_ckpt: str = "best"  # "best" | "last" — which checkpoint to use in the predict stage.
    extra_callbacks: tuple[str, ...] = ()
    kwargs: Mapping[str, Any] = field(default_factory=dict)  # extra arguments for lightning.Trainer only (e.g., gradient_clip_val).

    def __post_init__(self) -> None:
        object.__setattr__(self, "seeds", _freeze_tuple(self.seeds))
        object.__setattr__(self, "extra_callbacks", _freeze_tuple(self.extra_callbacks))
        object.__setattr__(self, "kwargs", _freeze_kwargs(self.kwargs))
        if self.max_epochs <= 0:
            raise ValueError(f"max_epochs > 0 required: {self.max_epochs}")
        if self.patience < 0:
            raise ValueError(f"patience >= 0 required: {self.patience}")
        if self.lr <= 0:
            raise ValueError(f"lr(max_lr) must be positive: {self.lr}")
        if self.init_lr <= 0:
            raise ValueError(f"init_lr must be positive: {self.init_lr}")
        if self.final_lr <= 0:
            raise ValueError(f"final_lr must be positive: {self.final_lr}")
        if self.warmup_epochs < 0:
            raise ValueError(f"warmup_epochs >= 0 required: {self.warmup_epochs}")
        if self.lr_lora is not None and self.lr_lora <= 0:
            raise ValueError(f"lr_lora must be positive: {self.lr_lora}")
        if self.lr_fusion is not None and self.lr_fusion <= 0:
            raise ValueError(f"lr_fusion must be positive: {self.lr_fusion}")
        if self.num_workers < 0:
            raise ValueError(f"num_workers >= 0 required: {self.num_workers}")
        if self.head_warmup_epochs < 0:
            raise ValueError(f"head_warmup_epochs >= 0 required: {self.head_warmup_epochs}")
        if self.predict_ckpt not in ("best", "last"):
            raise ValueError(
                f"predict_ckpt must be 'best' or 'last': {self.predict_ckpt!r}"
            )


@dataclass(frozen=True)
class EnsembleSpec:
    """Ensemble (stacking) pipeline spec.

    bases is a list of PredictionSet artifact names. Each name refers to an artifact made by a ``train`` or ``predict``
    runner.
    """

    strategy: str  # MetaLearner registry key
    bases: tuple[str, ...] = ()
    meta_model: str | None = None  # "xgboost" | "ridge" | "logreg" | None
    calibrator: str | None = None
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "bases", _freeze_tuple(self.bases))
        object.__setattr__(self, "kwargs", _freeze_kwargs(self.kwargs))


@dataclass(frozen=True)
class EvaluationSpec:
    """Evaluation/comparison stage spec."""

    benchmark: str = "tdc_admet"
    aggregate: str = "mean"  # "mean" | "median"
    compare_to: tuple[str, ...] = ()  # names of artifacts to compare against
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "compare_to", _freeze_tuple(self.compare_to))
        object.__setattr__(self, "kwargs", _freeze_kwargs(self.kwargs))


# ---------------------------------------------------------------------------- top level


VALID_KINDS = ("train", "precompute", "predict", "stack", "evaluate")


@dataclass(frozen=True)
class ExperimentSpec:
    """Top-level spec for one experiment — the form that a Recipe (YAML) serializes to.

    Args:
        name: experiment name (becomes the artifact directory name).
        kind: run type. One of ``VALID_KINDS``.
        dataset / features / model / loss / trainer / ensemble / evaluation:
            Only some fields are meaningful depending on kind (see validate()).
        notes: free-form memo. Exposed to indexing, search and lineage metadata.
    """

    name: str
    kind: str
    dataset: DatasetSpec | None = None
    features: FeatureSpec | None = None
    model: ModelSpec | None = None
    loss: LossSpec | None = None
    trainer: TrainerSpec | None = None
    ensemble: EnsembleSpec | None = None
    evaluation: EvaluationSpec | None = None
    notes: str = ""

    def __post_init__(self) -> None:
        if self.kind not in VALID_KINDS:
            raise ValueError(f"kind must be one of {VALID_KINDS}: {self.kind!r}")
        if not self.name or not isinstance(self.name, str):
            raise ValueError(f"name must be a non-empty string: {self.name!r}")

    def validate(self) -> None:
        """Check required fields per kind. Raises ValueError on failure."""
        required: dict[str, tuple[str, ...]] = {
            "train": ("dataset", "features", "model", "loss", "trainer"),
            "precompute": ("features",),
            "predict": ("dataset",),
            "stack": ("ensemble",),
            "evaluate": ("evaluation",),
        }
        missing = [name for name in required[self.kind] if getattr(self, name) is None]
        if missing:
            raise ValueError(
                f"ExperimentSpec(kind={self.kind!r}) missing required fields: {missing}"
            )


# ---------------------------------------------------------------------------- serialization helpers


def spec_to_dict(spec: Any) -> Any:
    """Recursively convert a dataclass (spec) or container to plain dict / list / scalar.

    Why:
        Used for recipe lineage hashing and YAML saving. Unlike ``dataclasses.asdict``,
        it correctly handles both MappingProxyType and nested dataclasses.
    """
    if spec is None or isinstance(spec, (str, int, float, bool)):
        return spec
    if isinstance(spec, (tuple, list)):
        return [spec_to_dict(x) for x in spec]
    if isinstance(spec, (dict, MappingProxyType)):
        return {k: spec_to_dict(v) for k, v in spec.items()}
    if is_dataclass(spec):
        return {f.name: spec_to_dict(getattr(spec, f.name)) for f in fields(spec)}
    raise TypeError(f"type cannot be serialized: {type(spec)}")
