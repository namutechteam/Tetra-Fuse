"""MultitaskLitModule — spec-driven multi-task LightningModule.

Assembly flow (Step B design, 2026-05-01):
    1. ``BackboneSpec`` → BACKBONES.build → primary representation ``H (B, D_main)``.
       For DMPNN, ``batch["X_d"]`` (descriptor stack) is concatenated inside chemprop
       ``MPNN.fingerprint`` after the backbone output, giving ``D_main = d_h + d_xd``.
    2. Modality vectors (consumed keys excluded) are taken in ``FeatureSpec.embeddings`` order to
       build the list ``[H_1, ..., H_K, *embeddings]``. **Descriptors do not enter fusion** — they are
       already absorbed by the backbone's X_d concat.
    3. If ``FusionSpec`` is given, the fusion module is created via FUSIONS.build; otherwise the
       backbone output is used directly (single backbone + descriptors-only case).
    4. ``HeadSpec`` → HEADS.build → ``preds (B, n_tasks)``.
    5. ``LossSpec`` → LOSSES.build → training/validation loss computation.

This generalizes the four branches of the legacy ``GroupedTaskUncertaintyMPNN._encode``
(pipeline_mtl.py:1056-1129) — LoRA / frozen MoLFormer / frozen UniMol2 / legacy concat — into
spec + adapter form. It handles a single trainable backbone combined with frozen auxiliary modalities.

Batch dict contract:
    Backbone-specific keys + ``modalities`` (= embeddings only) + ``targets`` + (optional)
    ``sample_weights``. The per-backbone input is dispatched by ``_INPUT_ADAPTERS``.

    Example) DMPNN backbone (descriptors=[rdkit2d, xtb], embeddings=[molformer])::

        {
            "bmg": <chemprop.BatchMolGraph>,
            "V_d": <Tensor> | None,
            "X_d": (B, 204),  # rdkit2d(200) + xtb(4) — fingerprint concatenates these after H.
            "modalities": {"molformer": (B, 768)},  # goes into fusion only.
            "targets": (B, n_tasks),
            "sample_weights": (B,),
        }

    Example) MoLFormer-LoRA backbone::

        {
            "token_ids": (B, L),
            "attention_mask": (B, L),
            "modalities": {},
            "targets": (B, n_tasks),
        }

Lazy import:
    ``lightning`` is imported at the top level of this module (required for LightningModule inheritance).
    However, the ``qadmet.modules`` ``__init__`` does not import this sub-package, so importing
    ``qadmet.modules`` itself does not pull in lightning.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import lightning as L
import torch
from torch import Tensor, nn

from qadmet.core.specs import AuxLossSpec, BackboneSpec, FusionSpec, HeadSpec, LossSpec
from qadmet.modules.backbones import BACKBONES
from qadmet.modules.backbones._adapter_gnn import AdapterGNNBlock
from qadmet.modules.fusion import FUSIONS
from qadmet.modules.heads import HEADS
from qadmet.modules.losses import LOSSES

# ---------------------------------------------------------------------------- input adapters

#: Backbone forward call adapter: ``(backbone_module, batch_dict) -> Tensor (B, D)``.
BackboneAdapter = Callable[[nn.Module, Mapping[str, Any]], Tensor]

_INPUT_ADAPTERS: dict[str, BackboneAdapter] = {}


def register_input_adapter(backbone_type: str) -> Callable[[BackboneAdapter], BackboneAdapter]:
    """Decorator that registers an adapter for a backbone type.

    Why:
        The forward signature differs per backbone (DMPNN: bmg/V_d/X_d, MoLFormer-LoRA:
        token_ids/attention_mask, UniMol2-LoRA: vendored batch dict). Dispatch is kept outside
        the LitModule body so that new adapters can be registered without branching logic inside it.

    Returns:
        The registration decorator. Re-registering an existing key raises ``KeyError``.
    """

    def deco(fn: BackboneAdapter) -> BackboneAdapter:
        if backbone_type in _INPUT_ADAPTERS:
            raise KeyError(f"input adapter already registered: {backbone_type!r}")
        _INPUT_ADAPTERS[backbone_type] = fn
        return fn

    return deco


@register_input_adapter("dmpnn")
def _dmpnn_adapter(backbone: nn.Module, batch: Mapping[str, Any]) -> Tensor:
    return backbone(batch["bmg"], V_d=batch.get("V_d"), X_d=batch.get("X_d"))


@register_input_adapter("molformer_lora")
def _molformer_adapter(backbone: nn.Module, batch: Mapping[str, Any]) -> Tensor:
    """MoLFormer-LoRA input — STL uses a top-level batch key; multi-backbone MTL uses the consumed slot."""
    if "token_ids" in batch:
        return backbone(batch["token_ids"], batch["attention_mask"])
    consumed: Mapping[str, Tensor] = batch.get("__consumed__") or {}
    if "molformer_tokens" in consumed:
        mt = consumed["molformer_tokens"]
        # mt: (B, 2L) float — first L = token_ids, last L = attention_mask. The backbone expects long.
        L = mt.shape[1] // 2
        return backbone(mt[:, :L].long(), mt[:, L:].long())
    raise KeyError(
        "molformer_lora adapter: requires either batch['token_ids'] or "
        "consumed['molformer_tokens']."
    )


@register_input_adapter("unimol2_lora")
def _unimol2_adapter(backbone: nn.Module, batch: Mapping[str, Any]) -> Tensor:
    """STL: ``batch['unimol2_batch']``. Multi-backbone MTL: retrieve the dict from the ``__consumed__`` slot."""
    if "unimol2_batch" in batch:
        return backbone(**batch["unimol2_batch"])
    consumed: Mapping[str, Any] = batch.get("__consumed__") or {}
    for k, payload in consumed.items():
        if isinstance(payload, dict):
            return backbone(**payload)
    raise KeyError(
        "unimol2_lora adapter: requires either batch['unimol2_batch'] or "
        "a dict in consumed[<unimol2_lmdb-like>]."
    )


@register_input_adapter("chemeleon")
def _chemeleon_adapter(backbone: nn.Module, batch: Mapping[str, Any]) -> Tensor:
    return backbone(batch["bmg"], V_d=batch.get("V_d"), X_d=batch.get("X_d"))


@register_input_adapter("graphmvp")
def _graphmvp_adapter(backbone: nn.Module, batch: Mapping[str, Any]) -> Tensor:
    """STL: ``batch['graphmvp_data']``. Multi-backbone MTL: retrieve from the ``__consumed__`` slot.

    The payload is a ``torch_geometric.data.Batch`` (collate turns SMILES → PyG Data → Batch).
    Lightning's ``move_data_to_device`` only recognizes dict/Tensor, so this adapter moves the
    PyG Batch directly to the backbone parameter device.
    """
    pyg_batch = None
    if "graphmvp_data" in batch:
        pyg_batch = batch["graphmvp_data"]
    else:
        consumed: Mapping[str, Any] = batch.get("__consumed__") or {}
        if "graphmvp_data" in consumed:
            pyg_batch = consumed["graphmvp_data"]
    if pyg_batch is None:
        raise KeyError(
            "graphmvp adapter: requires either batch['graphmvp_data'] or "
            "consumed['graphmvp_data']."
        )
    try:
        device = next(p.device for p in backbone.parameters() if p.requires_grad)
    except StopIteration:
        device = next(backbone.parameters()).device
    pyg_batch = pyg_batch.to(device)
    return backbone(pyg_batch)


@register_input_adapter("mlp_embedding")
def _mlp_embedding_adapter(backbone: nn.Module, batch: Mapping[str, Any]) -> Tensor:
    """Precomputed-embedding passthrough — multi-backbone MTL uses the ``__consumed__`` slot,
    STL retrieves the single modality tensor from the top level.

    The consumed payload is a ``(B, d)`` float Tensor (the embedding removed from the modalities dict).
    It uses the same ``__consumed__`` handling as the molformer_lora adapter, but with a plain tensor rather than tokens.
    """
    consumed: Mapping[str, Any] = batch.get("__consumed__") or {}
    for payload in consumed.values():
        if isinstance(payload, Tensor):
            return backbone(payload)
    # STL fallback: the case where modalities contains only a single tensor modality.
    modalities: Mapping[str, Any] = batch.get("modalities") or {}
    tensors = [v for v in modalities.values() if isinstance(v, Tensor)]
    if len(tensors) == 1:
        return backbone(tensors[0])
    raise KeyError(
        "mlp_embedding adapter: requires a tensor in consumed[<embedding>] or a single "
        "tensor modality."
    )


# ---------------------------------------------------------------------------- LitModule


class MultitaskLitModule(L.LightningModule):
    """Spec-driven multi-task LightningModule.

    Args:
        backbone_spec: BackboneSpec — primary trainable trunk.
        head_spec: HeadSpec — ``linear`` | ``grouped``, etc.
        loss_spec: LossSpec — ``mixed_task_uncertainty`` | ``kendall_uncertainty``.
        n_tasks: Number of output tasks.
        task_types: ``"regression"`` / ``"classification"`` labels of length ``n_tasks``.
        fusion_spec: FusionSpec | None. If None, the primary backbone output is used directly,
            with no auxiliary modalities or extra backbones.
        extra_backbone_specs: Additional trainable trunks. If a BackboneSpec's ``consumes`` is
            non-empty, those modality keys are excluded from the fusion modality stack and are
            passed to the backbone adapter via ``batch['__consumed__']`` (legacy phase1.4a — D-MPNN + LoRA-MoLFormer).
        ordered_tasks: Task name order used by HeadSpec.type=="grouped" or the lineage metadata.
        modality_dims: Auxiliary modality name → dimension. Only **embeddings keys** need to be included
            (descriptors flow through the backbone X_d and never enter the modalities dict).
            Consumed keys must also be inside embeddings (e.g. molformer_tokens for LoRA-MoLFormer).
        descriptors / embeddings: The two fields of FeatureSpec, taken as-is.
            Descriptors flow directly into the backbone (DMPNN) X_d and are excluded from fusion inputs.
            Only embeddings join the fusion inputs, and consumed keys are routed to extra backbones.
        task_to_group / groups: Additional arguments for GroupedHead.
        task_weights: (n_tasks,) inverse-freq weight tensor (optional).
        fusion_output_dim: Fallback when ``output_dim`` is absent from FusionSpec.kwargs.
        lr: max_lr of the Noam schedule (head/fusion/non-LoRA params).
        init_lr: Starting lr of the Noam warmup.
        final_lr: Ending lr of the Noam cooldown.
        warmup_epochs: Noam warmup duration (in epochs).
        lr_lora: If non-None, parameters whose names contain ``"lora_"`` are grouped separately
            and use ``lr_lora`` (equivalent to the legacy ``run_stl_*_lora.configure_optimizers``).
            If None, a single lr is used.

    Note:
        This class is responsible only for **module assembly**, independent of the training data
        pipeline (Step 3.6). The forward input is assumed to be a dict produced by the collate
        function, and an adapter per backbone type performs the dispatch.
    """

    def __init__(
        self,
        *,
        backbone_spec: BackboneSpec,
        head_spec: HeadSpec,
        loss_spec: LossSpec,
        n_tasks: int,
        task_types: list[str],
        fusion_spec: FusionSpec | None = None,
        extra_backbone_specs: tuple[BackboneSpec, ...] = (),
        ordered_tasks: list[str] | None = None,
        modality_dims: Mapping[str, int] | None = None,
        descriptors: tuple[str, ...] = (),
        embeddings: tuple[str, ...] = (),
        task_to_group: Mapping[str, str] | None = None,
        groups: list[str] | None = None,
        task_weights: Tensor | None = None,
        fusion_output_dim: int = 300,
        lr: float = 1e-3,
        init_lr: float = 1e-4,
        final_lr: float = 1e-4,
        warmup_epochs: int = 2,
        lr_lora: float | None = None,
        lr_fusion: float | None = None,
        aux_loss_spec: AuxLossSpec | None = None,
        head_warmup_epochs: int = 0,
    ) -> None:
        super().__init__()

        if len(task_types) != n_tasks:
            raise ValueError(
                f"len(task_types)={len(task_types)} != n_tasks={n_tasks}"
            )

        self.lr = lr
        self.init_lr = init_lr
        self.final_lr = final_lr
        self.warmup_epochs = warmup_epochs
        self.lr_lora = lr_lora
        self.lr_fusion = lr_fusion
        self.head_warmup_epochs = int(head_warmup_epochs)
        # Plain-bool cache so that once head freeze has been activated, the trainable state need not
        # be set every epoch after unfreezing. Even if the head is frozen when configure_optimizers is
        # called, the optimizer holds the parameter, so it trains automatically after unfreezing
        # (only requires_grad is toggled).
        self._head_warmup_state: bool | None = None
        self.n_tasks = n_tasks
        # For diagnostics: accumulates per-task mean loss per epoch
        self._task_loss_epoch_means: list[list[float]] = []
        self._task_loss_batch_sum: list[float] | None = None
        self._task_loss_batch_n: int = 0
        self.task_types: list[str] = list(task_types)
        self.ordered_tasks: list[str] | None = (
            list(ordered_tasks) if ordered_tasks is not None else None
        )
        self.descriptors: tuple[str, ...] = tuple(descriptors)
        self.embeddings: tuple[str, ...] = tuple(embeddings)
        # Descriptors flow directly into backbone X_d, so they never enter the modality dict.
        # Consumes validation and fusion modality inputs target embeddings only.
        self._modality_keys: list[str] = list(self.embeddings)
        # ---- backbones (primary + extras) ----
        all_specs: tuple[BackboneSpec, ...] = (backbone_spec, *extra_backbone_specs)
        consumed_keys: list[str] = []
        for s in all_specs:
            if s.type not in _INPUT_ADAPTERS:
                raise KeyError(
                    f"No input adapter registered for backbone type {s.type!r}. "
                    f"Registered keys: {sorted(_INPUT_ADAPTERS)}"
                )
            for k in s.consumes:
                if k in consumed_keys:
                    raise ValueError(
                        f"modality {k!r} is consumed by two backbones simultaneously — "
                        f"a modality can be consumed by only one backbone."
                    )
                consumed_keys.append(k)
        self._backbone_types: list[str] = [s.type for s in all_specs]
        self._backbone_consumes: list[tuple[str, ...]] = [tuple(s.consumes) for s in all_specs]
        self._consumed_keys: tuple[str, ...] = tuple(consumed_keys)

        backbones: list[nn.Module] = []
        backbone_out_dims: list[int] = []
        for s in all_specs:
            bb = BACKBONES.build(s)
            d = getattr(bb, "output_dim", None)
            if not isinstance(d, int) or d <= 0:
                raise AttributeError(
                    f"backbone {s.type!r} must expose ``output_dim: int`` "
                    f"(received: {d!r})"
                )
            backbones.append(bb)
            backbone_out_dims.append(d)
        # For compatibility with single-backbone use, self.backbone is exposed as the primary, and a ModuleList is also kept.
        self.backbones: nn.ModuleList = nn.ModuleList(backbones)
        self.backbone: nn.Module = backbones[0]

        # ---- AdapterGNN PEFT diagnostic hooks ----
        # Targets only the paper-faithful ``AdapterGNNBlock``. The legacy ``AdapterGINBlock``
        # (lora_gin kind) includes an internal residual, so separating its delta is ambiguous and it is excluded.
        # Key convention: f"adapter/{bb_type}_{bb_idx}/{container}_{j}".
        self._adapter_blocks_meta: list[tuple[str, AdapterGNNBlock]] = []
        self._adapter_stats: dict[str, dict[str, list[Tensor]]] = {}
        for bb_idx, (bb_type, bb) in enumerate(zip(self._backbone_types, self.backbones)):
            for container_name in ("pre_adapters", "post_adapters", "adapter_blocks"):
                mlist = getattr(bb, container_name, None)
                if mlist is None:
                    continue
                for j, blk in enumerate(mlist):
                    if not isinstance(blk, AdapterGNNBlock):
                        continue
                    key = f"adapter/{bb_type}_{bb_idx}/{container_name}_{j}"
                    self._adapter_blocks_meta.append((key, blk))
                    blk.register_forward_hook(self._make_adapter_hook(key))

        # ---- LoRA PEFT diagnostics (weight-space ΔW) ----
        # The peft ``lora.Linear`` holds lora_A/lora_B ModuleDicts — discovered by duck typing
        # (keeps the backbone's lazy peft import design: peft is not imported here).
        # Unlike AdapterGNN's γ gate, LoRA's B is 0-initialized, so ΔW=scaling·(B@A) growing from 0
        # is itself the counterpart of γ. It is measured directly from the weights in on_train_epoch_end
        # (no forward hook needed; one GPU sync per epoch). molformer_lora / unimol2_lora are both
        # captured automatically.
        self._lora_modules_meta: list[tuple[str, nn.Module]] = []
        for bb_idx, (bb_type, bb) in enumerate(zip(self._backbone_types, self.backbones)):
            for mod_name, m in bb.named_modules():
                if hasattr(m, "lora_A") and hasattr(m, "lora_B"):
                    key = f"lora/{bb_type}_{bb_idx}/{mod_name}"
                    self._lora_modules_meta.append((key, m))

        # ---- fusion ----
        modality_dims_d: dict[str, int] = dict(modality_dims or {})
        if self._modality_keys:
            missing = [k for k in self._modality_keys if k not in modality_dims_d]
            if missing:
                raise ValueError(f"missing modality_dims: {missing}")

        # Consumed-key validation — must be inside embeddings (descriptors flow to backbone X_d,
        # so they are not valid consume targets).
        for k in self._consumed_keys:
            if k not in self._modality_keys:
                raise ValueError(
                    f"backbone consumes={k!r} is not in features.embeddings. "
                    f"Add that modality to the recipe's features.embeddings or fix consumes. "
                    f"(Descriptors flow to backbone X_d, so they are not valid consume targets.)"
                )

        # Fusion modality inputs = modality keys excluding consumed ones.
        self._fusion_modality_keys: list[str] = [
            k for k in self._modality_keys if k not in self._consumed_keys
        ]
        n_fusion_inputs = len(backbone_out_dims) + len(self._fusion_modality_keys)
        if self._fusion_modality_keys and fusion_spec is None:
            raise ValueError(
                "Auxiliary modalities are present but FusionSpec is None — the merge method must be specified"
            )
        if len(extra_backbone_specs) > 0 and fusion_spec is None:
            raise ValueError("FusionSpec is required when extra_backbone_specs is given")

        if fusion_spec is not None and n_fusion_inputs >= 2:
            input_dims = list(backbone_out_dims) + [
                modality_dims_d[k] for k in self._fusion_modality_keys
            ]
            fkwargs: dict[str, Any] = dict(fusion_spec.kwargs)
            fkwargs.setdefault("output_dim", fusion_output_dim)
            # The group_routed fusion requires the same groups list as the head — injected automatically.
            # The head's groups and the fusion's groups axis must correspond 1:1 for group_idx to match.
            if fusion_spec.type == "group_routed":
                if groups is None:
                    raise ValueError(
                        "fusion.type='group_routed' requires groups based on head.routing. "
                        "Set head.type to 'grouped' or 'grouped_routed'."
                    )
                fkwargs.setdefault("groups", list(groups))
            fusion_cls = FUSIONS.get(fusion_spec.type)
            self.fusion: nn.Module | None = fusion_cls(input_dims=input_dims, **fkwargs)
            head_input_dim = self.fusion.output_dim
        else:
            # Single backbone, single input: fusion bypassed.
            self.fusion = None
            head_input_dim = backbone_out_dims[0]
        self._fusion_fallback_type: str | None = (
            fusion_spec.fallback if fusion_spec is not None else None
        )
        self.fusion_spec: FusionSpec | None = fusion_spec
        self._last_alpha: Tensor | None = None  # sidecar: saves alpha after encode()

        # ---- head ----
        head_cls = HEADS.get(head_spec.type)
        head_kwargs: dict[str, Any] = dict(head_spec.kwargs)
        if head_spec.type in ("grouped", "grouped_routed"):
            if not self.ordered_tasks or task_to_group is None or not groups:
                raise ValueError(
                    f"head_spec.type={head_spec.type!r} requires "
                    "ordered_tasks, task_to_group, and groups"
                )
            self.head = head_cls(
                input_dim=head_input_dim,
                ordered_tasks=self.ordered_tasks,
                task_to_group=dict(task_to_group),
                groups=list(groups),
                **head_kwargs,
            )
        elif head_spec.type == "linear":
            self.head = head_cls(input_dim=head_input_dim, n_tasks=n_tasks, **head_kwargs)
        else:
            # Heads registered in the future: assumes the generic signature (input_dim/n_tasks).
            self.head = head_cls(input_dim=head_input_dim, n_tasks=n_tasks, **head_kwargs)

        # ---- loss ----
        loss_cls = LOSSES.get(loss_spec.type)
        loss_kwargs: dict[str, Any] = dict(loss_spec.kwargs)
        self._use_gradnorm: bool = loss_spec.type == "mixed_task_gradnorm"
        self._use_pcgrad: bool = loss_spec.type == "mixed_task_uncertainty_pcgrad"
        if loss_spec.type == "mixed_task_uncertainty_pcgrad":
            # Kendall UW + PCGrad (manual_optimization). This branch takes priority — calls the base subclass.
            self.loss_module = loss_cls(
                n_tasks=n_tasks,
                task_types=list(task_types),
                task_weights=task_weights,
                classification=loss_spec.classification,
                regression=loss_spec.regression,
                **loss_kwargs,
            )
            self.automatic_optimization = False
            # PCGrad shared-parameter cache (filled in setup_pcgrad_params after configure_optimizers).
            self._pcgrad_shared_params_cache: list[nn.Parameter] | None = None
            self._pcgrad_shared_shapes_cache: list[torch.Size] | None = None
            if aux_loss_spec is not None and aux_loss_spec.weight > 0:
                raise NotImplementedError(
                    "Simultaneous use of mixed_task_uncertainty_pcgrad + aux_loss is not supported."
                )
        elif loss_spec.type == "mixed_task_uncertainty":
            self.loss_module = loss_cls(
                n_tasks=n_tasks,
                task_types=list(task_types),
                task_weights=task_weights,
                classification=loss_spec.classification,
                regression=loss_spec.regression,
                **loss_kwargs,
            )
        elif loss_spec.type == "mixed_task_gradnorm":
            self.loss_module = loss_cls(
                n_tasks=n_tasks,
                task_types=list(task_types),
                task_weights=task_weights,
                classification=loss_spec.classification,
                regression=loss_spec.regression,
                **loss_kwargs,
            )
            # The GradNorm algorithm separates the main backward and the w-aux backward into two stages,
            # which cannot be expressed with Lightning automatic optimization.
            self.automatic_optimization = False
            # Initial L̄_k(0) — filled lazily on the first batch. Registered as a buffer to avoid
            # host synchronization on clone (DDP compatible).
            self.register_buffer(
                "gradnorm_L_init", torch.ones(n_tasks), persistent=True
            )
            # Even if gradnorm_L_init is restored from a checkpoint on resume, a Python-attribute
            # set flag would reset to False and be overwritten on the first step (a previous bug).
            # Promoted to a BoolTensor buffer so it persists together with state_dict.
            self.register_buffer(
                "_gradnorm_L_init_set",
                torch.zeros((), dtype=torch.bool),
                persistent=True,
            )
            # Shared-layer parameters are resolved in setup() (after the backbones are fully built).
            self._gradnorm_shared_params_cache: list[Tensor] | None = None
            if aux_loss_spec is not None and aux_loss_spec.weight > 0:
                raise NotImplementedError(
                    "Simultaneous use of mixed_task_gradnorm + aux_loss is not supported."
                )
        elif loss_spec.type == "single_task":
            if n_tasks != 1 or len(task_types) != 1:
                raise ValueError(
                    f"single_task supports only n_tasks=1 (n_tasks={n_tasks}, "
                    f"task_types={task_types!r})"
                )
            self.loss_module = loss_cls(
                task_type=task_types[0],
                classification=loss_spec.classification,
                regression=loss_spec.regression,
                **loss_kwargs,
            )
        else:
            raise NotImplementedError(
                f"loss_spec.type={loss_spec.type!r} — not supported in Step 3.5/3.6"
            )

        # ---- per-modality aux loss (optional) ----
        # Attaches a separate head + loss instance to each backbone's pre-fusion output H_i.
        # Diagnostic signal: if aux_loss/i is small, modality i alone still carries task signal.
        # Disabled when aux_loss_spec is None or weight == 0.
        self.aux_loss_spec: AuxLossSpec | None = aux_loss_spec
        self.aux_heads: nn.ModuleList | None = None
        self.aux_loss_modules: nn.ModuleList | None = None
        self._last_H_list: list[Tensor] | None = None  # sidecar saved after encode()
        if aux_loss_spec is not None and aux_loss_spec.weight > 0:
            if aux_loss_spec.head_type != "linear":
                raise NotImplementedError(
                    f"aux_loss.head_type={aux_loss_spec.head_type!r} is not supported "
                    f"(only 'linear' for now)"
                )
            self.aux_heads = nn.ModuleList(
                [nn.Linear(d, n_tasks) for d in backbone_out_dims]
            )
            aux_loss_type = aux_loss_spec.loss_type or loss_spec.type
            if aux_loss_type != "mixed_task_uncertainty":
                raise NotImplementedError(
                    f"aux_loss.loss_type={aux_loss_type!r} is not supported "
                    f"(only 'mixed_task_uncertainty' for now)"
                )
            aux_loss_cls = LOSSES.get(aux_loss_type)
            self.aux_loss_modules = nn.ModuleList([
                aux_loss_cls(
                    n_tasks=n_tasks,
                    task_types=list(task_types),
                    task_weights=task_weights,
                    classification=loss_spec.classification,
                    regression=loss_spec.regression,
                )
                for _ in backbones
            ])

    # ---- core forward ----

    def encode(self, batch: Mapping[str, Any]) -> Tensor:
        """Batch dict → fused/raw representation Z.

        Flow:
            1. Move consumed modality keys out of ``modalities`` into a ``__consumed__`` slot,
               producing an augmented batch. Each backbone adapter reads its own consumes keys
               and converts them into input.
            2. Collect ``H_i`` in the order primary + extra backbones.
            3. If fusion exists, combine ``[H_1, ..., H_K, *non_consumed_modalities]``.
            4. If no fusion, return the single backbone output.

        Args:
            batch: Backbone input keys + (if present) a ``modalities`` dict.

        Returns:
            (B, head_input_dim) tensor.
        """
        modalities: Mapping[str, Tensor] = batch.get("modalities") or {}
        if self._modality_keys:
            missing = [k for k in self._modality_keys if k not in modalities]
            if missing:
                raise KeyError(f"keys missing from batch['modalities']: {missing}")

        # Inject the consumed slot into the batch (adapters read it as ``batch['__consumed__']``).
        if self._consumed_keys:
            consumed_payload = {k: modalities[k] for k in self._consumed_keys}
            aug_batch = dict(batch)
            existing = aug_batch.get("__consumed__")
            aug_batch["__consumed__"] = (
                {**existing, **consumed_payload} if existing else consumed_payload
            )
        else:
            aug_batch = batch

        H_list: list[Tensor] = []
        for bb_type, bb in zip(self._backbone_types, self.backbones):
            adapter = _INPUT_ADAPTERS[bb_type]
            H_list.append(adapter(bb, aug_batch))

        # Sidecar for aux loss / diagnostics — preserve the per-modality outputs before fusion is called.
        if self.aux_loss_modules is not None:
            self._last_H_list = list(H_list)

        if self.fusion is None:
            return H_list[0]

        # ---- per-sample modality presence mask (B, K) — blocks fusion alpha for missing modalities ----
        # collate injects ``{modality_key: (B,) bool}`` into ``batch['modality_present']``.
        # The presence of a backbone slot is the AND of the modalities that backbone consumes.
        # The presence of a fusion modality slot is that modality's present mask (all True if absent).
        modality_present: Mapping[str, Tensor] = batch.get("modality_present") or {}
        if modality_present and hasattr(self.fusion, "set_presence_mask"):
            B = H_list[0].size(0)
            device = H_list[0].device
            slot_presence: list[Tensor] = []
            for consumes in self._backbone_consumes:
                if not consumes:
                    slot_presence.append(torch.ones(B, dtype=torch.bool, device=device))
                else:
                    p = torch.ones(B, dtype=torch.bool, device=device)
                    for k in consumes:
                        if k in modality_present:
                            p = p & modality_present[k].to(device=device, dtype=torch.bool)
                    slot_presence.append(p)
            for k in self._fusion_modality_keys:
                if k in modality_present:
                    slot_presence.append(modality_present[k].to(device=device, dtype=torch.bool))
                else:
                    slot_presence.append(torch.ones(B, dtype=torch.bool, device=device))
            presence_mask = torch.stack(slot_presence, dim=1)  # (B, K)
            self.fusion.set_presence_mask(presence_mask)

        embeds = list(H_list) + [modalities[k] for k in self._fusion_modality_keys]
        z, alpha = self.fusion(embeds)
        # Save alpha sidecar (used by entropy reg / sigma coupling)
        if self.training and alpha is not None:
            self._last_alpha = alpha
        # The alpha distribution is for training diagnostics. Future fusions that do not return alpha
        # are fine, since the forward signature has been unified.
        if self.training and alpha is not None and alpha.dim() == 2 and alpha.size(1) > 1:
            for i in range(alpha.size(1)):
                self.log(
                    f"alpha_{i}",
                    alpha[:, i].mean(),
                    on_step=False,
                    on_epoch=True,
                    batch_size=alpha.size(0),
                )
            # Enhanced alpha diagnostic logging
            alpha_max_mean = alpha.max(dim=1)[0].mean()
            alpha_min_mean = alpha.min(dim=1)[0].mean()
            self.log(
                "alpha_max_mean",
                alpha_max_mean,
                on_step=False,
                on_epoch=True,
                batch_size=alpha.size(0),
            )
            self.log(
                "alpha_min_mean",
                alpha_min_mean,
                on_step=False,
                on_epoch=True,
                batch_size=alpha.size(0),
            )

        # GR-MF: per-(group, modality) alpha logging. Applies to fusions that expose group_alpha.
        # This is the key signal for checking whether robust_attention's collapse structurally disappears in GR-MF.
        group_alpha = getattr(self.fusion, "last_group_alpha", None)
        if (
            self.training
            and group_alpha is not None
            and group_alpha.dim() == 3
        ):
            G, K = group_alpha.size(1), group_alpha.size(2)
            groups_names = getattr(self.fusion, "groups", None)
            B_alpha = group_alpha.size(0)
            for g in range(G):
                gname = (
                    groups_names[g] if groups_names and g < len(groups_names) else f"g{g}"
                )
                row = group_alpha[:, g, :].mean(dim=0)  # (K,)
                for k in range(K):
                    self.log(
                        f"group_alpha/{gname}/m{k}",
                        row[k],
                        on_step=False,
                        on_epoch=True,
                        batch_size=B_alpha,
                    )
                self.log(
                    f"group_alpha_max/{gname}",
                    row.max(),
                    on_step=False,
                    on_epoch=True,
                    batch_size=B_alpha,
                )
                self.log(
                    f"group_alpha_min/{gname}",
                    row.min(),
                    on_step=False,
                    on_epoch=True,
                    batch_size=B_alpha,
                )
        return z

    def forward(self, batch: Mapping[str, Any]) -> Tensor:  # type: ignore[override]
        Z = self.encode(batch)
        return self.head(Z)

    # ---- loss dispatch ----

    def _compute_loss(
        self,
        preds: Tensor,
        targets: Tensor,
        sample_weights: Tensor | None,
    ) -> Tensor:
        return self.loss_module(preds, targets, sample_weights)

    # ---- Lightning hooks ----

    def on_train_epoch_start(self) -> None:
        """Fusion temperature annealing + warmup toggle (RobustAttention) + head freeze."""
        # Head warmup: the head is frozen for the first N epochs of training, so checkpoint selection
        # starts only after the gate/adapters have learned to some extent. Gradients still flow through
        # the head output to the fusion gate (only the head's own weight updates are stopped).
        if self.head_warmup_epochs > 0:
            should_freeze = self.current_epoch < self.head_warmup_epochs
            if self._head_warmup_state != should_freeze:
                for p in self.head.parameters():
                    p.requires_grad = not should_freeze
                self._head_warmup_state = should_freeze
            self.log("train/head_frozen", float(should_freeze), on_epoch=True)
        if hasattr(self.fusion, "set_tau") and self.fusion_spec is not None:
            tau_init = self.fusion_spec.kwargs.get("tau_init", 2.0)
            tau_min = self.fusion_spec.kwargs.get("tau_min", 0.5)
            anneal_epochs = self.fusion_spec.kwargs.get("anneal_epochs", 50)
            # progress: 0 (epoch 0) → 1 (epoch >= anneal_epochs)
            progress = min(1.0, self.current_epoch / max(1, anneal_epochs))
            tau = tau_init - (tau_init - tau_min) * progress
            self.fusion.set_tau(tau)
            self.log("train/fusion_tau", tau)
        if hasattr(self.fusion, "set_warmup_active") and self.fusion_spec is not None:
            warmup_epochs = self.fusion_spec.kwargs.get("warmup_epochs", 0)
            active = self.current_epoch < warmup_epochs
            self.fusion.set_warmup_active(active)
            self.log("train/fusion_warmup", float(active))

    def _gate_kl_to_uniform(self) -> Tensor | None:
        """KL(α || uniform_K) regularization term over GR-MF group_alpha.

        Purpose:
            The static gate (group_routed) has no per-sample input dependence, so there is no per-sample
            RGR dynamic. However, gradient-based concentration can sharpen α toward a one-hot direction
            (a standard result in Switch-Transformer / Aux-Loss-Free MoE). A KL-to-uniform term gently
            pulls the group-level mean α toward uniform.

        Returns a scalar (averaged over B and n_groups). Returns None if gate_kl_weight is absent or
        if group_alpha is not exposed.
        """
        spec = getattr(self, "fusion_spec", None)
        if spec is None:
            return None
        weight = float(getattr(spec, "gate_kl_weight", 0.0) or 0.0)
        if weight <= 0:
            return None
        alpha = getattr(self.fusion, "_last_group_alpha", None)
        if alpha is None or alpha.dim() != 3:
            return None
        K = alpha.size(-1)
        # KL(p || uniform_K) = Σ p · log(p · K) = -H(p) + log K.
        log_K = float(torch.tensor(float(K)).log())
        kl = (alpha * (alpha.clamp_min(1e-12).log() + log_K)).sum(dim=-1).mean()
        self.log("train/gate_kl", kl.detach(), on_step=False, on_epoch=True)
        return weight * kl

    def training_step(self, batch: Mapping[str, Any], batch_idx: int = 0) -> Tensor:
        if self._use_gradnorm:
            return self._gradnorm_training_step(batch, batch_idx)
        if self._use_pcgrad:
            return self._pcgrad_training_step(batch, batch_idx)
        preds = self.forward(batch)
        loss = self._compute_loss(
            preds, batch["targets"], batch.get("sample_weights")
        )

        # GR-MF gate load-balance: KL(group_alpha || uniform_K).
        kl_term = self._gate_kl_to_uniform()
        if kl_term is not None:
            loss = loss + kl_term

        # Entropy regularization (RobustAttention/UncertaintyAttention)
        if (
            getattr(self, "fusion_spec", None) is not None
            and self.fusion_spec.entropy_weight > 0
            and getattr(self, "_last_alpha", None) is not None
        ):
            alpha = self._last_alpha
            # H(alpha) = -sum(alpha * log(alpha))
            H = -(alpha * (alpha + 1e-8).log()).sum(dim=-1).mean()
            loss = loss - self.fusion_spec.entropy_weight * H  # maximize H
            self.log("train/fusion_entropy", H.detach())

        # Sigma coupling (UncertaintyAttention): loss_module.log_vars → set_sigma_signal
        if (
            hasattr(self.fusion, "set_sigma_signal")
            and hasattr(self.loss_module, "log_vars")
        ):
            sigma_mean = (
                self.loss_module.log_vars.detach().exp().sqrt().mean().item()
            )
            self.fusion.set_sigma_signal(sigma_mean)

        # Per-modality aux loss — diagnoses each backbone's standalone learning ability + regularization.
        if self.aux_loss_modules is not None and self._last_H_list is not None:
            targets = batch["targets"]
            sw = batch.get("sample_weights")
            aux_total: Tensor | None = None
            for i, (aux_head, aux_mod, H_i) in enumerate(
                zip(self.aux_heads, self.aux_loss_modules, self._last_H_list)
            ):
                aux_pred = aux_head(H_i)
                aux_loss_i = aux_mod(aux_pred, targets, sw)
                self.log(
                    f"aux_loss/{i}",
                    aux_loss_i.detach(),
                    on_step=False,
                    on_epoch=True,
                    batch_size=preds.size(0),
                )
                aux_total = aux_loss_i if aux_total is None else aux_total + aux_loss_i
            if aux_total is not None:
                loss = loss + self.aux_loss_spec.weight * aux_total
                self.log(
                    "aux_loss/total",
                    aux_total.detach(),
                    on_step=False,
                    on_epoch=True,
                    batch_size=preds.size(0),
                )

        self.log(
            "train_loss",
            loss,
            prog_bar=True,
            on_epoch=True,
            batch_size=preds.size(0),
        )
        if hasattr(self.loss_module, "_last_task_loss"):
            tl = self.loss_module._last_task_loss.cpu().tolist()
            if self._task_loss_batch_sum is None:
                self._task_loss_batch_sum = [0.0] * self.n_tasks
            for i, v in enumerate(tl):
                self._task_loss_batch_sum[i] += v
            self._task_loss_batch_n += 1
        return loss

    def on_train_epoch_end(self) -> None:
        if self._task_loss_batch_sum is not None and self._task_loss_batch_n > 0:
            means = [s / self._task_loss_batch_n for s in self._task_loss_batch_sum]
            self._task_loss_epoch_means.append(means)
            self._task_loss_batch_sum = None
            self._task_loss_batch_n = 0
        if hasattr(self.loss_module, "log_vars") and self.ordered_tasks:
            sigmas = (self.loss_module.log_vars / 2).exp().detach().cpu()
            for i, name in enumerate(self.ordered_tasks):
                self.log(f"sigma/{name}", sigmas[i].item(), on_epoch=True)
        # GradNorm: per-task w logging (same interface as Kendall σ).
        if self._use_gradnorm and self.ordered_tasks:
            w_cpu = self.loss_module.w.detach().cpu()
            for i, name in enumerate(self.ordered_tasks):
                self.log(f"gradnorm_w/{name}", w_cpu[i].item(), on_epoch=True)
        # AdapterGNN PEFT diagnostics: (a) per-block γ + (b) delta RMS / rel-delta.
        #   gamma: signed scalar (paper init=0; should grow slowly to be normal).
        #   gamma_abs: magnitude tracking, since γ can be learned to be either positive or negative.
        #   delta_rms: ||s·A(x)||_RMS — the amount by which the adapter actually perturbs the backbone distribution.
        #   rel_delta: ||delta||_RMS / ||input||_RMS — perturbation ratio relative to the input
        #     (the standard PEFT diagnostic in the LoRA literature; looking only at |γ| is insensitive, so it is paired).
        for key, blk in self._adapter_blocks_meta:
            g = blk.gamma.detach().item()
            self.log(f"{key}/gamma", g, on_epoch=True)
            self.log(f"{key}/gamma_abs", abs(g), on_epoch=True)
            s = self._adapter_stats.get(key)
            if s and s["d_rms"]:
                d_mean = torch.stack(s["d_rms"]).mean().item()
                r_mean = torch.stack(s["rel"]).mean().item()
                self.log(f"{key}/delta_rms", d_mean, on_epoch=True)
                self.log(f"{key}/rel_delta", r_mean, on_epoch=True)
                s["d_rms"].clear()
                s["rel"].clear()
        # LoRA PEFT diagnostics: ΔW = scaling·(B@A). Because B is 0-initialized, the quantity growing from 0
        #   is the counterpart of AdapterGNN's γ.
        #   dW_norm: ‖ΔW‖_F — absolute magnitude by which LoRA has moved away from the base.
        #   rel_dW:  ‖ΔW‖_F / ‖W_base‖_F — ratio relative to the base weight (standard PEFT diagnostic).
        for key, m in self._lora_modules_meta:
            adapters = list(getattr(m, "active_adapters", None) or m.lora_A.keys())
            for a in adapters:
                A = m.lora_A[a].weight.detach()          # (r, in)
                B = m.lora_B[a].weight.detach()           # (out, r)
                scaling = float(m.scaling[a])
                dW = (B @ A) * scaling                     # (out, in)
                dW_norm = dW.norm().item()
                suffix = "" if a == "default" else f"_{a}"
                self.log(f"{key}/dW_norm{suffix}", dW_norm, on_epoch=True)
                base = getattr(getattr(m, "base_layer", m), "weight", None)
                if base is not None:
                    rel = dW_norm / (base.detach().norm().item() + 1e-12)
                    self.log(f"{key}/rel_dW{suffix}", rel, on_epoch=True)

    def _make_adapter_hook(self, key: str):
        """Forward hook factory for AdapterGNNBlock.

        During training (``self.training``), the hook accumulates the RMS of input and output as 0-d tensors
        on every batch. ``.item()`` calls are deferred until epoch end, limiting GPU sync to once per epoch
        (avoids per-batch sync).
        """

        def hook(_mod: nn.Module, inputs: tuple, output: Tensor) -> None:
            if not self.training:
                return
            with torch.no_grad():
                x = inputs[0].detach()
                d = output.detach()
                x_rms = x.pow(2).mean().sqrt()
                d_rms = d.pow(2).mean().sqrt()
                s = self._adapter_stats.setdefault(key, {"d_rms": [], "rel": []})
                s["d_rms"].append(d_rms)
                s["rel"].append(d_rms / (x_rms + 1e-12))

        return hook

    def validation_step(self, batch: Mapping[str, Any], batch_idx: int = 0) -> Tensor:
        preds = self.forward(batch)
        loss = self._compute_loss(
            preds, batch["targets"], batch.get("sample_weights")
        )
        self.log(
            "val_loss",
            loss,
            prog_bar=True,
            on_epoch=True,
            batch_size=preds.size(0),
        )
        # Aux loss is logged for diagnostics only — not included in val_loss / early-stop signals.
        # Generalization of the main task is determined by the main head; aux tracks each backbone's standalone learning ability.
        if self.aux_loss_modules is not None and self._last_H_list is not None:
            targets = batch["targets"]
            sw = batch.get("sample_weights")
            with torch.no_grad():
                for i, (aux_head, aux_mod, H_i) in enumerate(
                    zip(self.aux_heads, self.aux_loss_modules, self._last_H_list)
                ):
                    aux_pred = aux_head(H_i)
                    aux_val_i = aux_mod(aux_pred, targets, sw)
                    self.log(
                        f"aux_val_loss/{i}",
                        aux_val_i.detach(),
                        on_step=False,
                        on_epoch=True,
                        batch_size=preds.size(0),
                    )
        return loss

    # ---- GradNorm path ----

    def _resolve_gradnorm_shared_params(self) -> list[Tensor]:
        """Resolve the parameters whose gradient norm GradNorm measures.

        Resolution rules:
            1) If ``loss_module.shared_layer_name`` is set, search the LitModule attribute by dotted path.
               If the result is an ``nn.Module``, use only its ``weight``; if it is an ``nn.Parameter``, use it directly.
            2) If None, auto-detect the ``weight`` of the primary backbone's last ``nn.Linear``
               (the last layer right before the head for typical trunks such as CheMeleon/AdapterGIN).

        Returns:
            list[Tensor] (only requires_grad=True). If the result is empty, raises ``ValueError``.
        """
        if self._gradnorm_shared_params_cache is not None:
            return self._gradnorm_shared_params_cache

        name: str | None = getattr(self.loss_module, "shared_layer_name", None)
        params: list[Tensor] = []

        if name is not None and name.strip():
            obj: Any = self
            for part in name.split("."):
                if part.isdigit():
                    obj = obj[int(part)]
                else:
                    obj = getattr(obj, part)
            if isinstance(obj, nn.Parameter):
                if obj.requires_grad:
                    params.append(obj)
            elif isinstance(obj, nn.Module):
                w = getattr(obj, "weight", None)
                if isinstance(w, nn.Parameter) and w.requires_grad:
                    params.append(w)
                else:
                    # Arbitrary nn.Module — all trainable parameters inside it.
                    params.extend(p for p in obj.parameters() if p.requires_grad)
            else:
                raise TypeError(
                    f"shared_layer={name!r} is neither nn.Module nor nn.Parameter: {type(obj)}"
                )
        else:
            # auto-detect: the weight of the backbone's last nn.Linear.
            last_linear: nn.Linear | None = None
            for m in self.backbone.modules():
                if isinstance(m, nn.Linear) and m.weight.requires_grad:
                    last_linear = m
            if last_linear is None:
                raise ValueError(
                    "GradNorm shared_layer auto-detect failed: the backbone has no trainable "
                    "nn.Linear. Specify it explicitly via loss.kwargs.shared_layer."
                )
            params = [last_linear.weight]

        if not params:
            raise ValueError(
                f"GradNorm shared_layer does not expose trainable parameters (name={name!r})."
            )
        self._gradnorm_shared_params_cache = params
        return params

    def _gradnorm_training_step(
        self, batch: Mapping[str, Any], batch_idx: int = 0
    ) -> Tensor:
        """Manual optimization: GradNorm two-stage backward + LR scheduler step.

        Lightning automatic_optimization=False mode. ``self.optimizers()`` returns
        (main_opt, w_opt); ``self.lr_schedulers()`` returns only the main scheduler.
        """
        opt_main, opt_w = self.optimizers()
        sched = self.lr_schedulers()

        preds = self.forward(batch)
        targets = batch["targets"]
        sw = batch.get("sample_weights")

        # 1) per-task mean loss (graph preserved)
        L_k = self.loss_module.per_task_losses(preds, targets, sw)  # (K,)

        # 2) L̄_k(0): lazily filled on the first step. Tasks whose value is 0 are replaced with 1 (division-safe).
        #    The set flag is a buffer, so if resume restores it as True it is not reinitialized.
        if not bool(self._gradnorm_L_init_set):
            L_init_local = L_k.detach().clone()
            L_init_local = torch.where(
                L_init_local > 1e-8,
                L_init_local,
                torch.ones_like(L_init_local),
            )
            self.gradnorm_L_init.copy_(L_init_local)
            self._gradnorm_L_init_set.fill_(True)

        # 3) ||∇_W L̄_k||_2 (scalar constant). create_graph=False → blocks W gradient flow.
        shared_params = self._resolve_gradnorm_shared_params()
        K = self.n_tasks
        G_const_parts: list[Tensor] = []
        for k in range(K):
            grads = torch.autograd.grad(
                L_k[k],
                shared_params,
                retain_graph=True,
                allow_unused=True,
            )
            sq_sum = torch.zeros((), device=L_k.device, dtype=L_k.dtype)
            for g in grads:
                if g is not None:
                    sq_sum = sq_sum + (g.detach() ** 2).sum()
            G_const_parts.append(sq_sum.clamp_min(1e-12).sqrt())
        G_const = torch.stack(G_const_parts)  # (K,) detached

        # 4) G_W^(k) = w_k · G_const_k. Differentiable only with respect to w.
        w = self.loss_module.w
        G_w = w * G_const  # (K,)

        # 5) target_k = mean_k G_w · r_k^α (no grad, no L_grad backward into w via target).
        with torch.no_grad():
            L_tilde = (L_k.detach() / self.gradnorm_L_init).clamp_min(1e-8)
            r = L_tilde / L_tilde.mean().clamp_min(1e-8)
            target = (G_w.detach().mean() * r.pow(self.loss_module.alpha)).detach()

        # 6) L_grad → updates only w.
        L_grad = (G_w - target).abs().sum()

        # 7) Main loss: w.detach() removes w's contribution to the main backward.
        L_main = (w.detach() * L_k).sum()
        # GR-MF gate load-balance: KL(group_alpha || uniform_K). Added only to L_main
        # (L_grad updates only w, so it is kept separate). The KL graph connects to the fusion alpha
        # node from forward — it is backpropagated together in manual_backward(L_main).
        kl_term = self._gate_kl_to_uniform()
        if kl_term is not None:
            L_main = L_main + kl_term

        opt_main.zero_grad(set_to_none=True)
        opt_w.zero_grad(set_to_none=True)
        # The backward of L_main consumes the L_k graph, so L_grad is run first (retain_graph).
        # Because G_const is already detached, the L_grad backward does not flow into W.
        self.manual_backward(L_grad, retain_graph=True)
        self.manual_backward(L_main)
        opt_main.step()
        opt_w.step()

        # 8) w renormalize → sum=K + individual values hard-bounded to [0.3, 3.0].
        # Why bound: if one task monopolizes w (e.g. 4.5×), the LoRA delta overfits that one task
        # and learning for the remaining K-1 tasks stalls. The original Chen 2018 paper has no bound,
        # but divergence was observed in the LoRA + 22-task ADMET combination.
        # Order: clamp → renormalize → final clamp. Renormalization can slightly break the bound,
        # so clamp twice (sum=K is soft, individual bounds are hard).
        with torch.no_grad():
            w.data.clamp_(min=0.3, max=3.0)
            w.data.mul_(K / w.data.sum().clamp_min(1e-8))
            w.data.clamp_(min=0.3, max=3.0)

        # 9) per-step LR scheduler (manual because automatic_optimization=False).
        if sched is not None:
            if isinstance(sched, list):
                for s in sched:
                    s.step()
            else:
                sched.step()

        # 10) Logging + diagnostic sidecar (compatible with the existing mixed_task_uncertainty path).
        bs = preds.size(0)
        self.log("train_loss", L_main.detach(), prog_bar=True, on_epoch=True, batch_size=bs)
        self.log("gradnorm/aux_loss", L_grad.detach(), on_epoch=True, batch_size=bs)
        self.log("gradnorm/w_mean", w.detach().mean(), on_epoch=True, batch_size=bs)
        self.log("gradnorm/w_max", w.detach().max(), on_epoch=True, batch_size=bs)
        self.log("gradnorm/w_min", w.detach().min(), on_epoch=True, batch_size=bs)
        self.log("gradnorm/G_mean", G_const.detach().mean(), on_epoch=True, batch_size=bs)

        if hasattr(self.loss_module, "_last_task_loss"):
            tl = self.loss_module._last_task_loss.cpu().tolist()
            if self._task_loss_batch_sum is None:
                self._task_loss_batch_sum = [0.0] * self.n_tasks
            for i, v in enumerate(tl):
                self._task_loss_batch_sum[i] += v
            self._task_loss_batch_n += 1

        return L_main.detach()

    # ---- PCGrad path ----

    def _resolve_pcgrad_shared_params(self) -> tuple[list[nn.Parameter], list[torch.Size]]:
        """Parameters subject to PCGrad projection + shape cache.

        Scope:
            If ``loss_module.pcgrad_scope`` is ``"trunk"`` (default), the trainable parameters of the
            backbones + fusion + extra_backbones are used. If ``"all"``, the head is also included
            (loss_module.log_vars is excluded — it is task-specific, so PCGrad is meaningless for it).

        Returns:
            (params, shapes) — for autograd.grad calls and PCGrad flatten/unflatten.
        """
        if self._pcgrad_shared_params_cache is not None:
            assert self._pcgrad_shared_shapes_cache is not None
            return self._pcgrad_shared_params_cache, self._pcgrad_shared_shapes_cache

        scope: str = getattr(self.loss_module, "pcgrad_scope", "trunk")
        params: list[nn.Parameter] = []

        if scope == "trunk":
            sources: list[nn.Module] = list(self.backbones)
            if self.fusion is not None:
                sources.append(self.fusion)
            for mod in sources:
                for p in mod.parameters():
                    if p.requires_grad:
                        params.append(p)
        elif scope == "all":
            # Includes the head — excludes log_vars (task-specific).
            log_var_id = id(self.loss_module.log_vars)
            for p in self.parameters():
                if p.requires_grad and id(p) != log_var_id:
                    params.append(p)
        else:
            raise ValueError(f"pcgrad_scope={scope!r} — only 'trunk' | 'all' are supported")

        if not params:
            raise ValueError(
                f"The PCGrad shared_params set is empty (scope={scope!r}). "
                "Check the requires_grad parameters of the backbone/fusion."
            )

        shapes: list[torch.Size] = [p.shape for p in params]
        self._pcgrad_shared_params_cache = params
        self._pcgrad_shared_shapes_cache = shapes
        return params, shapes

    def _pcgrad_training_step(
        self, batch: Mapping[str, Any], batch_idx: int = 0
    ) -> Tensor:
        """Kendall UW + PCGrad manual optimization.

        Flow:
            1) forward → preds.
            2) loss_module.weighted_per_task_losses → (K,) Kendall-weighted task losses
               + scalar log_var regularizer + (K,) task_has_data mask.
            3) For each task k, autograd.grad(weighted_L_k, shared_params,
               retain_graph=True). Dead tasks are skipped.
            4) PCGrad projection → per-shared-param gradients.
            5) autograd.grad(total_loss, non_shared) → fills only head / log_vars.
               (The head is downstream of the trunk, so backprop is not propagated into the trunk →
               saves one trunk backward compared with a full backward. For DDP, the non_shared gradients
               are also manually all_reduced.)
            6) Overwrite shared params' .grad with the PCGrad result.
            7) opt.step() + scheduler.step().
        """
        from qadmet.modules.losses.pcgrad import (
            project_conflicting_gradients,
            cosine_conflict_rate,
        )

        opt = self.optimizers()
        sched = self.lr_schedulers()

        preds = self.forward(batch)
        targets = batch["targets"]
        sw = batch.get("sample_weights")

        # Kendall-weighted per-task loss + log_var reg (graph preserved).
        weighted_L_k, log_var_reg, task_has_data = self.loss_module.weighted_per_task_losses(
            preds, targets, sw
        )
        K = self.n_tasks

        shared_params, shapes = self._resolve_pcgrad_shared_params()
        eps = getattr(self.loss_module, "pcgrad_eps", 1e-12)

        # Per-task gradients — dead tasks are filled with a list of None.
        grads_per_task: list[list[Tensor | None]] = []
        valid_task: list[bool] = []
        has_data_cpu = task_has_data.detach().cpu().tolist()
        for k in range(K):
            if not has_data_cpu[k]:
                grads_per_task.append([None] * len(shared_params))
                valid_task.append(False)
                continue
            # autograd.grad: shared params only — head / log_vars excluded.
            # retain_graph=True is kept for the K calls. create_graph=False (second order not needed).
            grads_k = torch.autograd.grad(
                weighted_L_k[k],
                shared_params,
                retain_graph=True,
                allow_unused=True,
                create_graph=False,
            )
            grads_per_task.append(list(grads_k))
            valid_task.append(True)

        # PCGrad projection (Yu et al. 2020).
        projected = project_conflicting_gradients(
            grads_per_task, shapes, valid_task=valid_task, eps=eps,
        )

        # DDP synchronization — autograd.grad bypasses the DDP reducer, so the PCGrad gradient differs
        # per rank (DistributedSampler gives different batches to each rank). all_reduce(SUM)/world → MEAN
        # synchronizes them and restores the DDP assumption required by opt.step() (identical gradients on
        # all ranks). No-op outside DDP.
        import torch.distributed as dist
        ddp_active = dist.is_available() and dist.is_initialized()
        world = float(dist.get_world_size()) if ddp_active else 1.0
        if ddp_active:
            for g in projected:
                if g is None:
                    continue
                dist.all_reduce(g, op=dist.ReduceOp.SUM)
                g.div_(world)

        # Compute gradients for head / log_vars only. Previously, manual_backward(total_loss) backpropagated
        # the whole graph to fill the shared (trunk) .grad and then overwrote it with the PCGrad result,
        # discarding one full trunk backward. autograd.grad(total_loss, non_shared) backpropagates only
        # through the head and never enters the trunk (the head is downstream of the trunk), so the trunk
        # backward is skipped entirely — trunk backward count per step goes from K+1 to K. Because
        # autograd.grad bypasses the DDP reducer, the non_shared gradients are also manually all_reduced
        # for rank synchronization, just like projected.
        opt.zero_grad(set_to_none=True)
        total_loss = weighted_L_k.sum() + log_var_reg
        shared_id_set = {id(p) for p in shared_params}
        non_shared = [
            p for p in self.parameters()
            if p.requires_grad and id(p) not in shared_id_set
        ]
        if non_shared:
            non_shared_grads = torch.autograd.grad(
                total_loss, non_shared, allow_unused=True, retain_graph=False,
            )
            if ddp_active:
                for g in non_shared_grads:
                    if g is None:
                        continue
                    dist.all_reduce(g, op=dist.ReduceOp.SUM)
                    g.div_(world)
            for p, g in zip(non_shared, non_shared_grads):
                if g is not None:
                    p.grad = g.detach()

        # Overwrite shared params' .grad with the PCGrad result.
        for p, g_new in zip(shared_params, projected):
            if g_new is None:
                continue
            # If the PCGrad gradient is zero, keep it as zero — leaving it as None would make the optimizer
            # skip updating that parameter (the intent of set_to_none=True).
            p.grad = g_new.detach()

        opt.step()

        # Per-step LR scheduler (manual because automatic_optimization=False).
        if sched is not None:
            if isinstance(sched, list):
                for s in sched:
                    s.step()
            else:
                sched.step()

        # Diagnostic logging — cosine conflict rate / mean cosine. Signal that PCGrad is working.
        bs = preds.size(0)
        try:
            conflict_rate, mean_cos = cosine_conflict_rate(
                grads_per_task, shapes, valid_task=valid_task, eps=eps,
            )
            self.log("pcgrad/conflict_rate", float(conflict_rate), on_epoch=True, batch_size=bs)
            self.log("pcgrad/mean_cosine", float(mean_cos), on_epoch=True, batch_size=bs)
        except Exception:
            # A failure in diagnostics must not stop training.
            pass

        self.log("train_loss", total_loss.detach(), prog_bar=True, on_epoch=True, batch_size=bs)

        if hasattr(self.loss_module, "_last_task_loss"):
            tl = self.loss_module._last_task_loss.cpu().tolist()
            if self._task_loss_batch_sum is None:
                self._task_loss_batch_sum = [0.0] * self.n_tasks
            for i, v in enumerate(tl):
                self._task_loss_batch_sum[i] += v
            self._task_loss_batch_n += 1

        return total_loss.detach()

    def configure_optimizers(self):  # type: ignore[override]
        """Adam + Noam warmup schedule (equivalent to the legacy chemprop MPNN.configure_optimizers).

        Non-LoRA path: Adam(init_lr) + NoamLike LR scheduler (per step).
            Linear rise from init_lr to lr (max_lr) over warmup_epochs,
            then linear decay from lr to final_lr.

        LoRA path (``lr_lora`` set): AdamW(wd=0) with differential lr, no schedule.
            Equivalent to the legacy ``run_stl_molformer_lora.configure_optimizers``.
            The ``"lora_"`` match assumes PEFT standard naming (``lora_A``, ``lora_B``).

        Note:
            requires_grad=False parameters are ignored automatically by PyTorch.
        """
        from chemprop.schedulers import build_NoamLike_LRSched

        # GradNorm: main opt (everything else) + aux opt (loss_module.w only).
        # In Lightning manual_optimization mode, self.optimizers() returns both.
        if self._use_gradnorm:
            w_param: nn.Parameter = self.loss_module.w
            w_id = id(w_param)
            main_params: list[nn.Parameter] = [
                p for p in self.parameters()
                if p.requires_grad and id(p) != w_id
            ]
            main_opt = torch.optim.Adam(main_params, lr=self.init_lr)
            # The learning rate of GradNorm w is the same as main (paper recommendation; renormalization absorbs the scale).
            w_opt = torch.optim.Adam([w_param], lr=self.lr)
            steps_per_epoch = self.trainer.num_training_batches
            warmup_steps = self.warmup_epochs * steps_per_epoch
            cooldown_steps = (self.trainer.max_epochs - self.warmup_epochs) * steps_per_epoch
            main_sched = build_NoamLike_LRSched(
                main_opt, warmup_steps, cooldown_steps,
                self.init_lr, self.lr, self.final_lr,
            )
            return (
                [main_opt, w_opt],
                [{"scheduler": main_sched, "interval": "step"}],
            )

        if self.lr_lora is None:
            optimizer = torch.optim.Adam(self.parameters(), lr=self.init_lr)
            steps_per_epoch = self.trainer.num_training_batches
            warmup_steps = self.warmup_epochs * steps_per_epoch
            cooldown_steps = (self.trainer.max_epochs - self.warmup_epochs) * steps_per_epoch
            lr_sched = build_NoamLike_LRSched(
                optimizer, warmup_steps, cooldown_steps,
                self.init_lr, self.lr, self.final_lr,
            )
            if self._use_pcgrad:
                # manual_optimization mode: scheduler is returned as a list → self.lr_schedulers()
                # returns a single object → .step() is called manually in _pcgrad_training_step.
                return ([optimizer], [{"scheduler": lr_sched, "interval": "step"}])
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": lr_sched, "interval": "step"}}

        # Baseline comparison toggle — with `QADMET_LEGACY_WD=1` the legacy path (wd=0 for all groups) is restored.
        # Enabled for baseline training when validating the 4-modality overfit-defense package.
        import os
        if os.environ.get("QADMET_LEGACY_WD") == "1":
            lora_params: list = []
            gate_params: list = []
            fusion_params: list = []
            other_params: list = []
            for name, p in self.named_parameters():
                if not p.requires_grad:
                    continue
                if "lora_" in name:
                    lora_params.append(p)
                elif name == "fusion.group_gate":
                    gate_params.append(p)
                elif self.lr_fusion is not None and name.startswith("fusion."):
                    fusion_params.append(p)
                else:
                    other_params.append(p)
            if not lora_params:
                raise ValueError(
                    "lr_lora is set but no 'lora_' parameters were found."
                )
            legacy_groups: list[dict] = [
                {"params": lora_params, "lr": self.lr_lora, "weight_decay": 0.0},
                {"params": other_params, "lr": self.lr, "weight_decay": 0.0},
            ]
            if gate_params:
                legacy_groups.append(
                    {"params": gate_params, "lr": self.lr, "weight_decay": 0.0}
                )
            if self.lr_fusion is not None:
                if not fusion_params:
                    raise ValueError(
                        "lr_fusion is set but no 'fusion.*' parameters were found."
                    )
                legacy_groups.append(
                    {"params": fusion_params, "lr": self.lr_fusion, "weight_decay": 0.0}
                )
            return torch.optim.AdamW(legacy_groups)

        # Norm-layer parameters use wd=0 (standard convention). Identified by id (avoids unstable prefix matching).
        nodecay_ids: set[int] = set()
        for m in self.modules():
            if isinstance(
                m, (nn.LayerNorm, nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm)
            ):
                for p in m.parameters(recurse=False):
                    nodecay_ids.add(id(p))

        lora_params: list = []
        head_params: list = []
        gate_params: list = []
        fusion_params: list = []
        nodecay_params: list = []
        other_params: list = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if "lora_" in name:
                lora_params.append(p)
                continue
            is_nodecay = (
                id(p) in nodecay_ids
                or name.endswith(".bias")
                or name.endswith("log_vars")
                or name.endswith("log_precision")
            )
            if is_nodecay:
                nodecay_params.append(p)
            elif name == "fusion.group_gate":
                # The group-routing gate of GR-MF (24 scalars) gets its own group.
                # Learning is too slow with lr_fusion (a conservative value for modality_projs / cross_modal / output_proj)
                # (in v2, α spread was only 0.06pp over 7 epochs). Accelerated to the same lr as the head (self.lr),
                # with wd=0 (24 scalars need no decay).
                gate_params.append(p)
            elif name.startswith("head."):
                head_params.append(p)
            elif self.lr_fusion is not None and name.startswith("fusion."):
                fusion_params.append(p)
            else:
                other_params.append(p)
        if not lora_params:
            raise ValueError(
                "lr_lora is set but no 'lora_' parameters were found. "
                "Check that a LoRA-enabled backbone (molformer_lora / unimol2_lora) is in use."
            )
        # WD policy (overfit defense, based on the 4-modality recipe):
        #   head=0.05 (blocks overfitting on small-data tasks)
        #   fusion=0.01 / general backbone (adaptors, etc.)=0.01
        #   LoRA=0 (PEFT standard), Norm/bias/log_vars/log_precision=0
        groups: list[dict] = [
            {"params": lora_params, "lr": self.lr_lora, "weight_decay": 0.0},
        ]
        if head_params:
            groups.append({"params": head_params, "lr": self.lr, "weight_decay": 0.10})
        if gate_params:
            groups.append({"params": gate_params, "lr": self.lr, "weight_decay": 0.0})
        if other_params:
            groups.append({"params": other_params, "lr": self.lr, "weight_decay": 0.01})
        if nodecay_params:
            groups.append({"params": nodecay_params, "lr": self.lr, "weight_decay": 0.0})
        if self.lr_fusion is not None:
            if not fusion_params:
                raise ValueError(
                    "lr_fusion is set but no 'fusion.*' parameters were found."
                )
            groups.append(
                {"params": fusion_params, "lr": self.lr_fusion, "weight_decay": 0.01}
            )
        elif fusion_params:
            # If lr_fusion is not set, fusion is merged into the general lr group (wd=0.01).
            groups.append({"params": fusion_params, "lr": self.lr, "weight_decay": 0.01})
        return torch.optim.AdamW(groups)
