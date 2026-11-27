"""RobustAttentionFusion — anti-collapse modality fusion (tau annealing + dropout + residual).

Design:
    1. Map the K modalities into a shared projection space.
    2. Learn softmax alpha with a gate network.
    3. Modality dropout (training only): guarantees at least one modality is active.
    4. Temperature annealing (tau): softmax softens (sharp) → hardens as training progresses.
    5. Residual: weighted sum + mean(projected) residual → prevents information washout.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .registry import FUSIONS


@FUSIONS.register("robust_attention")
class RobustAttentionFusion(nn.Module):
    """Anti-collapse modality fusion with temperature annealing, dropout, residual.

    Args:
        input_dims: Embedding dimension of each modality (length K).
        output_dim: Shared projection dimension.
        tau_init: Initial softmax temperature (higher means a more uniform distribution).
        tau_min: Lower bound for annealing.
        anneal_epochs: Number of epochs until tau reaches tau_min.
        modality_dropout: Probability of zeroing out each modality during training (at least one stays active).
        residual: Whether to add the mean(projected) residual to the weighted sum.
        warmup_epochs: Warmup period in epochs. If > 0, the gate is frozen and alpha=1/K uniform
            is hard-coded for the first N epochs, giving the backbones time to adapt the
            pretrained features to the task. ``on_train_epoch_start`` in lit_module
            toggles this via ``set_warmup_active``.
    """

    def __init__(
        self,
        input_dims: list[int],
        output_dim: int = 300,
        tau_init: float = 2.0,
        tau_min: float = 0.5,
        anneal_epochs: int = 50,
        modality_dropout: float = 0.1,
        residual: bool = True,
        pre_norm: bool = False,
        warmup_epochs: int = 0,
    ) -> None:
        super().__init__()
        self.K = len(input_dims)
        self.output_dim = output_dim
        # self.tau_init = tau_init
        # self.tau_min = tau_min
        # self.anneal_epochs = max(1, anneal_epochs)
        self.modality_dropout = modality_dropout
        self.residual = residual
        self.pre_norm = pre_norm
        # self.warmup_epochs = warmup_epochs
        self.tau = tau_init  # current temperature
        self._warmup_active = False  # toggled from lit_module

        if self.K == 0:
            raise ValueError("RobustAttentionFusion requires at least one input.")

        # pre-LayerNorm: absorbs norm differences across modality inputs.
        # Recommended when the scales are asymmetric, e.g. CheMeleon (2048) vs MoLFormer/UniMol2 (768).
        if pre_norm:
            self.input_norms = nn.ModuleList([nn.LayerNorm(d) for d in input_dims])
        else:
            self.input_norms = None

        self.projs = nn.ModuleList([nn.Linear(d, output_dim) for d in input_dims])

        if self.K > 1:
            self.gate = nn.Sequential(
                nn.Linear(output_dim * self.K, output_dim),
                nn.ReLU(),
                nn.Linear(output_dim, self.K),
            )

    def set_tau(self, tau: float) -> None:
        """Set the temperature for the current epoch."""
        self.tau = tau

    def set_warmup_active(self, active: bool) -> None:
        """Toggle warmup mode. If active=True, the gate is frozen and alpha=1/K is forced.

        Why: early in training the gate (lr=1e-3) adapts far faster than the backbones
        (lr_lora=5e-5), so alpha collapses onto the modality with the strongest pretrained
        features. Ignoring the gate output during warmup lets the backbones adapt to the
        task sufficiently before the gate makes fusion decisions.
        """
        self._warmup_active = active
        if hasattr(self, "gate"):
            for p in self.gate.parameters():
                p.requires_grad = not active

    def set_presence_mask(self, mask: Tensor) -> None:
        """Per-sample modality presence mask applied to the next forward call only.

        Args:
            mask: ``(B, K)`` bool — True means that modality is used for the sample; False
                blocks its fusion alpha (softmax logit -inf). Called by the caller
                (LitModule.encode) right before forward. Automatically reset to None after forward.
        """
        self._presence_mask = mask

    def forward(self, embeddings: list[Tensor]) -> tuple[Tensor, Tensor]:
        """Fuse K embeddings using the learned alpha.

        Args:
            embeddings: List of K tensors, each (B, d_k).

        Returns:
            z_fused: (B, output_dim)
            alpha: (B, K) softmax weights
        """
        if len(embeddings) != self.K:
            raise ValueError(f"K={self.K} embeddings required, received: {len(embeddings)}")

        if self.input_norms is not None:
            embeddings = [norm(e) for norm, e in zip(self.input_norms, embeddings)]
        projected = [proj(e) for proj, e in zip(self.projs, embeddings)]

        if self.K == 1:
            alpha = torch.ones(projected[0].size(0), 1, device=projected[0].device)
            return projected[0], alpha

        # stack: (B, K, D)
        stacked = torch.stack(projected, dim=1)
        B, K, D = stacked.shape

        # warmup: bypass gate → uniform alpha=1/K (so only the backbones are trained).
        if self._warmup_active:
            alpha = torch.full((B, K), 1.0 / K, device=stacked.device, dtype=stacked.dtype)
            z_fused = (alpha.unsqueeze(-1) * stacked).sum(dim=1)
            if self.residual:
                z_fused = z_fused + stacked.mean(dim=1)
            return z_fused, alpha

        # gate logits
        cat = torch.cat(projected, dim=-1)  # (B, K*D)
        logits = self.gate(cat)  # (B, K)

        # modality dropout: during training, each modality is dropped independently per sample
        if self.training and self.modality_dropout > 0:
            mask = torch.rand(B, K, device=logits.device) > self.modality_dropout
            # if all were dropped → re-activate all (guarantees at least one modality)
            any_active = mask.any(dim=-1, keepdim=True)
            mask = mask | ~any_active
            logits = logits.masked_fill(~mask, -1e9)

        # per-sample presence mask: missing modalities get alpha 0 (softmax logit -inf).
        # Rows with every modality missing are pre-removed by collate, but defensively
        # fall back to a uniform distribution for fully-missing rows (prevents NaN).
        presence = getattr(self, "_presence_mask", None)
        if presence is not None:
            presence = presence.to(device=logits.device)
            any_present = presence.any(dim=-1, keepdim=True)
            safe_presence = presence | ~any_present  # only rows that are entirely False become all True
            logits = logits.masked_fill(~safe_presence, -1e9)
            self._presence_mask = None  # reset until the next forward

        # softmax with current temperature
        alpha = torch.softmax(logits / self.tau, dim=-1)  # (B, K)

        # weighted sum
        z_fused = (alpha.unsqueeze(-1) * stacked).sum(dim=1)  # (B, D)

        # residual: add mean(projected) → prevents information washout
        if self.residual:
            z_fused = z_fused + stacked.mean(dim=1)

        return z_fused, alpha
