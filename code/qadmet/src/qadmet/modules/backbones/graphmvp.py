"""GraphMVPBackbone — pretrained GraphMVP GIN (frozen) + AdapterGNN (trainable).

Design:
    - Loads the weights of the GraphMVP_hybrid (Eq.8) regression variant (GIN trained on OGB 9-d atom /
      3-d bond features) as frozen.
    - The frozen GIN is always in eval mode — BN running statistics are preserved even when ``train(mode)`` is called.
    - Pool → trainable ``self.proj`` (Linear + ReLU [+ Dropout]) outputs d_h dimensions.

Adapter modes (``adapter_kind``):
    - ``"paper"`` (default) — faithful implementation of AdapterGNN (Li et al., AAAI'24).
        * Each frozen GIN layer gets one pair of pre-adapter A1 and post-adapter A2 wired in **parallel**
          (exactly as paper Eq. 8):
            h_l = BN(MLP(MP(x_l))) + s1·A1(x_l) + s2·A2(MP(x_l))
            x_{l+1} = Dropout(ReLU(h_l))
        * Each adapter A: down → ReLU → up → BN (Eq. 7), externally scaled by s.
        * s1, s2 are each adapter's ``gamma`` (learnable scalar, init=0). At the start of training the
          adapter contribution is 0, so forward is exactly equal to the frozen-only baseline.
        * Only the ``mlp/eps/bond_encoder`` of the frozen ``GINConv`` are called inline to extract MP(x_l).
    - ``"lora_gin"`` (legacy) — the existing LoRA-style mini-GIN bottleneck (``AdapterGINBlock``).
        * One per frozen GIN layer output (LayerNorm + down + GIN + up + dropout).
        * up.weight is 0-initialized for a zero residual.

Lazy import:
    ``ogb`` / ``torch_geometric`` are imported only inside ``__init__`` (isolates heavy dependencies).

State_dict compatibility:
    The GraphMVP paper's weight file has the structure
    ``{'model': GIN_state_dict, 'model_3D': ..., 'AE_2D_3D_model': ..., 'AE_3D_2D_model': ...}``.
    This backbone extracts only the ``'model'`` key and loads it into the GIN with ``strict=False``.

Backward-compat:
    - The ``adaptor_dropout`` kwarg of earlier versions is accepted as an alias of ``adapter_dropout`` (deprecated).
    - The default ``adapter_kind`` changed to "paper" — existing trained weights are not compatible; retraining is required.
"""

from __future__ import annotations

import logging
import warnings
from typing import Literal

import torch.nn.functional as F
from torch import Tensor, nn

from ._adapter_gin import AdapterGINBlock
from ._adapter_gnn import AdapterGNNBlock
from .registry import BACKBONES

logger = logging.getLogger(__name__)

# The GraphMVP pretrained file is re-read for every (task, seed) module that gets
# built, so an unfiltered notice about that file would be printed dozens of times
# in a single run. The message describes the checkpoint, not the run, so each
# distinct text is reported once per process.
_WARNED_ONCE: set[str] = set()


def _warn_once(message: str, *args: object) -> None:
    text = message % args if args else message
    if text in _WARNED_ONCE:
        return
    _WARNED_ONCE.add(text)
    logger.warning("%s", text)


@BACKBONES.register("graphmvp")
class GraphMVPBackbone(nn.Module):
    """GraphMVP pretrained GIN (frozen) + AdapterGNN/AdapterGIN (trainable) wrapper.

    Args:
        d_h: Output dimension of ``self.proj`` (= ``output_dim``).
        checkpoint_path: Path to the GraphMVP ``.pth`` weights. If None, random-init smoke mode.
        num_layer: Number of GIN layers (paper default 5).
        emb_dim: GIN hidden / output dimension (paper default 300).
        JK: Jumping-knowledge mode — currently only ``"last"`` is supported.
        adapter_kind: ``"paper"`` (default, paper-faithful AdapterGNN) or
            ``"lora_gin"`` (legacy ``AdapterGINBlock``).
        adapter_bottleneck: Bottleneck dimension ``r`` of the adapter.
        adapter_dropout: Dropout of the adapter residual branch.
        use_edge_attr: Meaningful only for ``adapter_kind="lora_gin"`` — the mini-GIN inside the adapter
            uses edge_attr via the OGB BondEncoder. Ignored for ``"paper"`` (MLP-only adapter).
        proj_dropout: Dropout of ``self.proj`` (0 if absent).
        pool: Graph-level pooling — ``"mean"`` / ``"sum"`` / ``"max"``.
        adaptor_dropout: **Deprecated** — alias of ``adapter_dropout``.

    Attributes:
        output_dim: ``d_h``.
        adapter_kind: Adapter mode in use.
    """

    def __init__(
        self,
        d_h: int = 300,
        checkpoint_path: str | None = None,
        num_layer: int = 5,
        emb_dim: int = 300,
        JK: str = "last",
        adapter_kind: Literal["paper", "lora_gin"] = "paper",
        adapter_bottleneck: int = 64,
        adapter_dropout: float = 0.0,
        use_edge_attr: bool = True,
        proj_dropout: float = 0.0,
        pool: str = "mean",
        adaptor_dropout: float | None = None,
    ) -> None:
        super().__init__()
        import torch
        from torch_geometric.nn import (
            global_add_pool,
            global_max_pool,
            global_mean_pool,
        )

        from ._graphmvp_gin import GraphMVPGIN

        if JK != "last":
            raise ValueError(
                f"GraphMVPBackbone (Adapter variant) supports only JK='last' (received: {JK!r}). "
                "The insertion point of adapters is ambiguous for concat/max/sum modes — out of scope."
            )

        if adapter_kind not in ("paper", "lora_gin"):
            raise ValueError(
                f"adapter_kind must be 'paper' or 'lora_gin' (received: {adapter_kind!r})."
            )

        if adaptor_dropout is not None:
            warnings.warn(
                "GraphMVPBackbone: `adaptor_dropout` is deprecated — use `adapter_dropout`. "
                "Mapped to it as an alias for now.",
                DeprecationWarning,
                stacklevel=2,
            )
            adapter_dropout = adaptor_dropout

        gin = GraphMVPGIN(num_layer=num_layer, emb_dim=emb_dim, JK=JK, drop_ratio=0.0)
        if checkpoint_path is not None:
            ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            gin_state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            # The dimension of OGB AtomEncoder categorical embeddings can differ between the paper (2021) and current OGB
            # (e.g. chirality 4→5), so only keys whose shapes match are loaded.
            own_state = gin.state_dict()
            filtered = {
                k: v for k, v in gin_state.items()
                if k in own_state and v.shape == own_state[k].shape
            }
            shape_skipped = [
                (k, tuple(v.shape), tuple(own_state[k].shape))
                for k, v in gin_state.items()
                if k in own_state and v.shape != own_state[k].shape
            ]
            missing, unexpected = gin.load_state_dict(filtered, strict=False)
            if shape_skipped:
                _warn_once(
                    "GraphMVP GIN weights: %d keys skipped due to shape mismatch "
                    "(random init, then overwritten by the exported PEFT state_dict "
                    "if it carries them): %s",
                    len(shape_skipped), shape_skipped[:4],
                )
            if missing:
                _warn_once("GraphMVP GIN weights missing keys: %s", missing[:8])
            if unexpected:
                _warn_once("GraphMVP GIN weights unexpected keys: %s", unexpected[:8])
        else:
            logger.info("GraphMVP checkpoint_path=None — random-init smoke mode")

        self.gin = gin
        self.gin.requires_grad_(False)
        self.gin.eval()

        if pool == "mean":
            self._pool = global_mean_pool
        elif pool == "sum":
            self._pool = global_add_pool
        elif pool == "max":
            self._pool = global_max_pool
        else:
            raise ValueError(f"unknown pool: {pool!r}")

        self.adapter_kind = adapter_kind
        self.use_edge_attr = use_edge_attr

        if adapter_kind == "paper":
            # ---- paper-faithful: one pre/post adapter pair per frozen GIN layer ----
            self.pre_adapters = nn.ModuleList(
                [
                    AdapterGNNBlock(d=emb_dim, r=adapter_bottleneck, dropout=adapter_dropout)
                    for _ in range(num_layer)
                ]
            )
            self.post_adapters = nn.ModuleList(
                [
                    AdapterGNNBlock(d=emb_dim, r=adapter_bottleneck, dropout=adapter_dropout)
                    for _ in range(num_layer)
                ]
            )
            # legacy attr (no external dependency even though the ModuleList name no longer matches — new training)
            self.adapter_blocks = nn.ModuleList()
        else:
            # ---- legacy lora_gin: one adapter after each frozen GIN layer output ----
            self.adapter_blocks = nn.ModuleList(
                [
                    AdapterGINBlock(
                        d=emb_dim,
                        r=adapter_bottleneck,
                        with_edge_attr=use_edge_attr,
                        dropout=adapter_dropout,
                    )
                    for _ in range(num_layer)
                ]
            )

        # ---- trainable post-pool projection ----
        proj_layers: list[nn.Module] = [nn.Linear(emb_dim, d_h), nn.ReLU()]
        if proj_dropout > 0:
            proj_layers.append(nn.Dropout(proj_dropout))
        self.proj = nn.Sequential(*proj_layers)

        self.d_h = d_h
        self.output_dim = d_h
        self.num_layer = num_layer

    def train(self, mode: bool = True):
        """The frozen GIN always stays in eval mode (blocks propagation of Lightning's train()).

        Args:
            mode: Toggles train/eval only for the trainable submodules (adapters / proj).

        Returns:
            self.
        """
        super().train(mode)
        self.gin.eval()
        return self

    def forward(self, batch) -> Tensor:
        """PyG Batch → adapter-augmented graph embedding.

        Args:
            batch: ``torch_geometric.data.Batch`` (``x``, ``edge_index``, ``edge_attr``,
                ``batch`` index).

        Returns:
            ``(B, d_h)`` projection output.
        """
        x, edge_index, edge_attr = batch.x, batch.edge_index, batch.edge_attr

        # frozen atom encoder
        h = self.gin.atom_encoder(x)

        if self.adapter_kind == "paper":
            # paper Eq. (8) parallel wiring:
            #   h_l = BN(MLP(MP(x_l))) + A1(x_l) + A2(MP(x_l))
            #   x_{l+1} = ReLU(h_l) for inner layers; raw h_l for the last layer
            # (init with drop_ratio=0, so Dropout is omitted)
            for i in range(self.num_layer):
                xl = h
                gnn = self.gin.gnns[i]
                # MP(x_l): GINConv aggregation step (before the mlp is applied)
                edge_emb = gnn.bond_encoder(edge_attr)
                mp_out = (1 + gnn.eps) * xl + gnn.propagate(
                    edge_index, x=xl, edge_attr=edge_emb
                )
                # BN(MLP(MP(x_l))): frozen MLP + outer BN
                frozen_path = self.gin.batch_norms[i](gnn.mlp(mp_out))
                # parallel branches (each adapter returns s · A(·))
                a1 = self.pre_adapters[i](xl)
                a2 = self.post_adapters[i](mp_out)
                hl = frozen_path + a1 + a2
                # x_{l+1} = ReLU(h_l) for inner layers (last layer raw)
                h = F.relu(hl) if i < self.num_layer - 1 else hl
        else:
            # legacy: one adapter after each frozen GIN layer output
            for i in range(self.num_layer):
                h = self.gin.gnns[i](h, edge_index, edge_attr)
                h = self.gin.batch_norms[i](h)
                if i < self.num_layer - 1:
                    h = F.relu(h)
                h = self.adapter_blocks[i](h, edge_index, edge_attr)

        graph_h = self._pool(h, batch.batch)
        return self.proj(graph_h)
