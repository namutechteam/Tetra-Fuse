"""Multi-primary FiLM + cross-attention late fusion (symmetric FiLM).

Why:
    The single-primary ``film`` (CheMeleon main + auxiliary concat → γ/β) depends on the
    choice of primary for its results, and the auxiliary modalities are not first-class.
    ``multi_film`` makes each of the K modalities the primary exactly once (self-anchor
    residual + affine modulation by the remaining modalities), builds K branch
    representations, and then mixes them once, **late**, via modality-as-token cross-attention.

    ⚠ Fully symmetric fusion (every layer conditioning every other) is known in the molecular
    representation literature to cause modality collapse and unstable optimization (MuMo,
    arXiv:2510.23640, etc. deliberately choose asymmetry). To reduce that risk this module is
    designed as "weakly symmetric":
      - Each branch anchors its own primary through a self-residual (``+x_i``) (prevents washout).
      - Interaction happens only at one final cross-attention (late fusion), not conditioning at every layer.
      - Identity init + γ clamp + condition dropout + branch dropout block modulation blow-up
        and branch collapse.

Design:
    1. Branch i (each modality acts as primary):
         x_i = primary_proj_i(norm_i(e_i))                         ∈ R^D
         For each conditioner j≠i, (γ_ij, β_ij) = film_gen_ij(cond_proj_ij(e_j))
         γ_ij = clamp(1 + γ_pre_ij, [gamma_min, gamma_max])
         delta_i = mean_{j≠i}(γ_ij ⊙ x_i + β_ij)        ← parallel aggregation (mean: keeps scale stable)
         z_i = x_i + delta_i                              ← self-anchor residual
    2. stack(z_0..z_{K-1}) → (B, K, D)
    3. Cross-attention mixer: TransformerEncoderLayer × N (norm_first/gelu,
       modality-as-token self-attn). Same pattern as GR-MF (group_routed).
       Presence/branch-dropout are blocked via ``src_key_padding_mask``.
    4. Masked mean pool over branch tokens → (B, D).
    5. (optional) output_proj (Linear D→D, identity-init).

Anti-collapse mechanisms:
    - Condition dropout: during training, each conditioner is zeroed out per sample.
    - Branch dropout: during training, branch tokens fed to the mixer are masked per sample
      (at least one stays active) — defends against attention collapse onto a single branch.
    - Presence mask: a missing modality → its conditioner contribution is 0 and its branch token is masked.
    - Warmup: for the first N epochs, film_gen/cond_proj are frozen with identity modulation →
      the mixer only blends the raw primaries (gives the backbones time to adapt).
    - Identity init: last Linear of film_gen = 0 → starts with γ≈1, β≈0.

Note:
    To unify the forward signature, alpha is returned as a uniform ``(B, K)`` (cross-attention
    weights are not exposed by nn.TransformerEncoder — weak diagnostic meaning).
    It is natural to set entropy_weight to 0.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .registry import FUSIONS


@FUSIONS.register("multi_film")
class MultiFilmFusion(nn.Module):
    """Multi-primary FiLM branches + cross-attention late fusion.

    Args:
        input_dims: Length K. Input dimension of each modality. Each of the K modalities becomes
            the primary exactly once, producing K branches. K ≥ 2 required.
        output_dim: Branch projection / modulation dimension (= head input dimension).
        cond_hidden: Projection dimension of each conditioner (film_gen input).
        condition_dropout: Per-sample zero-out probability of each conditioner during training.
        film_init_identity: film_gen last Linear zero-initialized → starts with γ≈1, β≈0.
        pre_norm: Per-modality input LayerNorm (absorbs modality scale asymmetry).
        gamma_min / gamma_max: Clamp range for γ. With the residual, this bounds the lower limit of
            the x coefficient → blocks primary washout. Recommended 0.3 / 3.0. If both are None, no clamp.
        warmup_epochs: For the first N epochs, film_gen/cond_proj are frozen with identity modulation.
            lit_module ``on_train_epoch_start`` toggles this via ``set_warmup_active``.
        cross_modal_layers: Number of mixer TransformerEncoderLayers. If 0, no mixer; branches are
            mean-pooled.
        cross_modal_heads: Mixer nhead. Requires ``output_dim % heads == 0``.
        cross_modal_ffn_mult: Mixer FFN hidden = output_dim * mult.
        cross_modal_dropout: Mixer dropout.
        branch_dropout: Per-sample mask probability for branch tokens fed to the mixer during training
            (at least one stays active). Defends against branch collapse.
        use_output_proj: A single Linear(D, D, identity-init). GradNorm shared_layer candidate
            (passed through by every task's forward, always trainable).
    """

    def __init__(
        self,
        input_dims: list[int],
        output_dim: int = 300,
        cond_hidden: int = 256,
        condition_dropout: float = 0.2,
        film_init_identity: bool = True,
        pre_norm: bool = True,
        gamma_min: float | None = None,
        gamma_max: float | None = None,
        warmup_epochs: int = 0,
        cross_modal_layers: int = 1,
        cross_modal_heads: int = 4,
        cross_modal_ffn_mult: int = 4,
        cross_modal_dropout: float = 0.1,
        branch_dropout: float = 0.1,
        use_output_proj: bool = True,
    ) -> None:
        super().__init__()
        self.K = len(input_dims)
        if self.K < 2:
            raise ValueError(
                f"MultiFilmFusion requires K>=2 modalities (each modality is primary once), "
                f"K={self.K}."
            )
        if cross_modal_layers > 0 and output_dim % cross_modal_heads != 0:
            raise ValueError(
                f"output_dim({output_dim}) is not divisible by cross_modal_heads({cross_modal_heads})."
            )
        self.output_dim = output_dim
        self.condition_dropout = condition_dropout
        self.branch_dropout = branch_dropout
        self.warmup_epochs = warmup_epochs
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max
        self._warmup_active = False
        self._presence_mask: Tensor | None = None

        # conditioner indices for each branch i (excluding itself).
        self._cond_idx: list[list[int]] = [
            [j for j in range(self.K) if j != i] for i in range(self.K)
        ]

        if pre_norm:
            self.input_norms: nn.ModuleList | None = nn.ModuleList(
                [nn.LayerNorm(d) for d in input_dims]
            )
        else:
            self.input_norms = None

        # primary projection of branch i: d_i → output_dim
        self.primary_projs = nn.ModuleList(
            [nn.Linear(input_dims[i], output_dim) for i in range(self.K)]
        )

        # per conditioner j of branch i: (cond_proj, film_gen).
        # Nested ModuleLists: cond_projs[i][local_j], film_gens[i][local_j].
        self.cond_projs = nn.ModuleList()
        self.film_gens = nn.ModuleList()
        for i in range(self.K):
            cps = nn.ModuleList(
                [nn.Linear(input_dims[j], cond_hidden) for j in self._cond_idx[i]]
            )
            fgs = nn.ModuleList()
            for _ in self._cond_idx[i]:
                gen = nn.Sequential(
                    nn.Linear(cond_hidden, output_dim),
                    nn.ReLU(),
                    nn.Linear(output_dim, 2 * output_dim),
                )
                if film_init_identity:
                    nn.init.zeros_(gen[-1].weight)
                    nn.init.zeros_(gen[-1].bias)  # γ_pre=0 → γ=1, β=0
                fgs.append(gen)
            self.cond_projs.append(cps)
            self.film_gens.append(fgs)

        # cross-attention mixer (modality-as-token). Same pattern as GR-MF.
        if cross_modal_layers > 0:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=output_dim,
                nhead=cross_modal_heads,
                dim_feedforward=output_dim * cross_modal_ffn_mult,
                dropout=cross_modal_dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.cross_modal: nn.Module | None = nn.TransformerEncoder(
                enc_layer, num_layers=cross_modal_layers
            )
        else:
            self.cross_modal = None

        self.output_proj: nn.Linear | None
        if use_output_proj:
            self.output_proj = nn.Linear(output_dim, output_dim)
            nn.init.eye_(self.output_proj.weight)
            nn.init.zeros_(self.output_proj.bias)
        else:
            self.output_proj = None

    def set_warmup_active(self, active: bool) -> None:
        """Warmup toggle. active=True → freeze all film_gen/cond_proj and use identity modulation."""
        self._warmup_active = active
        for mlist in (self.film_gens, self.cond_projs):
            for branch in mlist:
                for m in branch:
                    for p in m.parameters():
                        p.requires_grad = not active

    def set_presence_mask(self, mask: Tensor) -> None:
        """Apply the modality presence (B, K) bool mask for one forward call only.

        ``mask[:, i]`` False → modality i is missing for that sample. Its token as the primary of
        branch i is masked in the mixer, and its contribution as a conditioner to other branches becomes 0.
        """
        self._presence_mask = mask

    def forward(self, embeddings: list[Tensor]) -> tuple[Tensor, Tensor]:
        if len(embeddings) != self.K:
            raise ValueError(f"K={self.K} embeddings required, received: {len(embeddings)}")

        if self.input_norms is not None:
            embeddings = [norm(e) for norm, e in zip(self.input_norms, embeddings)]

        x = [self.primary_projs[i](embeddings[i]) for i in range(self.K)]  # each (B, D)
        B, D = x[0].shape

        presence = self._presence_mask
        if presence is not None:
            presence = presence.to(device=x[0].device, dtype=torch.bool)
            # rows where every modality is missing → fall back to all present (prevents NaN).
            any_present = presence.any(dim=-1, keepdim=True)
            presence = presence | ~any_present
            self._presence_mask = None

        branch_out: list[Tensor] = []
        for i in range(self.K):
            xi = x[i]
            if self._warmup_active:
                branch_out.append(xi + xi)  # modulation identity + residual (consistent with film.py)
                continue
            deltas: list[Tensor] = []
            for local_j, j in enumerate(self._cond_idx[i]):
                c = self.cond_projs[i][local_j](embeddings[j])  # (B, cond_hidden)
                if presence is not None:
                    c = c * presence[:, j].unsqueeze(-1).to(c.dtype)
                if self.training and self.condition_dropout > 0:
                    drop = torch.rand(B, 1, device=c.device) < self.condition_dropout
                    c = c.masked_fill(drop, 0.0)
                gamma_beta = self.film_gens[i][local_j](c)  # (B, 2D)
                gamma_pre, beta = gamma_beta.chunk(2, dim=-1)
                gamma = 1.0 + gamma_pre
                if self.gamma_min is not None or self.gamma_max is not None:
                    gamma = gamma.clamp(min=self.gamma_min, max=self.gamma_max)
                deltas.append(gamma * xi + beta)
            delta = torch.stack(deltas, dim=0).mean(dim=0)  # parallel aggregation (mean)
            branch_out.append(xi + delta)  # self-anchor residual

        stacked = torch.stack(branch_out, dim=1)  # (B, K, D)

        # mixer key_padding_mask: True = ignore that branch token.
        kpm: Tensor | None = None
        if presence is not None:
            kpm = ~presence  # (B, K)
        if self.training and self.branch_dropout > 0:
            keep = torch.rand(B, self.K, device=stacked.device) > self.branch_dropout
            any_keep = keep.any(dim=-1, keepdim=True)
            keep = keep | ~any_keep  # rows where everything is dropped → keep everything
            drop = ~keep
            kpm = drop if kpm is None else (kpm | drop)
        if kpm is not None:
            # Defense against fully padded rows (presence + dropout together) → unmask everything.
            all_pad = kpm.all(dim=-1, keepdim=True)
            kpm = kpm & ~all_pad

        if self.cross_modal is not None:
            fused = self.cross_modal(stacked, src_key_padding_mask=kpm)  # (B, K, D)
        else:
            fused = stacked

        # masked mean pool over branch tokens.
        if kpm is not None:
            valid = (~kpm).unsqueeze(-1).to(fused.dtype)  # (B, K, 1)
            z = (fused * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        else:
            z = fused.mean(dim=1)

        if self.output_proj is not None:
            z = self.output_proj(z)

        # alpha sidecar (uniform for diagnostics — cross-attn weights not exposed).
        alpha = torch.full((B, self.K), 1.0 / self.K, device=z.device, dtype=z.dtype)
        return z, alpha
