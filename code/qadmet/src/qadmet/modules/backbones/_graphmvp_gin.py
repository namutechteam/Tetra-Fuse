"""GraphMVP GIN encoder — paper port (state_dict compatibility guaranteed).

A direct port of ``GNNComplete`` and ``GINConv`` from
GraphMVP/src_regression/models_complete_feature/molecule_gnn_model.py:62-125.
Changing module names or structure would prevent strict loading of the pretrained weights
(the ``"model"`` key state_dict of ``.pth``), so **module keys are kept identical to the paper code**
(``atom_encoder``, ``gnns[i].mlp``, ``gnns[i].eps``, ``gnns[i].bond_encoder``, ``batch_norms[i]``).

Lazy import:
    ``ogb`` / ``torch_geometric`` are imported at the top level of this module. The backbone side
    already calls it after a lazy import, so no additional isolation is needed.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
from torch_geometric.nn import MessagePassing


class GINConv(MessagePassing):
    """Equivalent to the GraphMVP src_regression GINConv (paper:12-30)."""

    def __init__(self, emb_dim: int, aggr: str = "add") -> None:
        super().__init__(aggr=aggr)
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim, 2 * emb_dim),
            nn.BatchNorm1d(2 * emb_dim),
            nn.ReLU(),
            nn.Linear(2 * emb_dim, emb_dim),
        )
        self.eps = nn.Parameter(torch.zeros(1))
        self.bond_encoder = BondEncoder(emb_dim=emb_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        edge_embedding = self.bond_encoder(edge_attr)
        return self.mlp(
            (1 + self.eps) * x + self.propagate(edge_index, x=x, edge_attr=edge_embedding)
        )

    def message(self, x_j: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        return F.relu(x_j + edge_attr)

    def update(self, aggr_out: torch.Tensor) -> torch.Tensor:
        return aggr_out


class GraphMVPGIN(nn.Module):
    """Equivalent to the GraphMVP src_regression ``GNNComplete`` (paper:62-125).

    Only the name changes from ``GNNComplete -> GraphMVPGIN``; sub-module keys are kept identical.
    forward takes only the explicit arguments (x, edge_index, edge_attr) (the PyG Data interface
    is unpacked by the backbone wrapper before calling).

    Args:
        num_layer: Number of GIN layers (paper default 5).
        emb_dim: Hidden / output dimension (paper default 300).
        JK: Jumping-knowledge mode — 'last' / 'concat' / 'max' / 'sum'.
        drop_ratio: Dropout probability on each layer's output (recommended 0 when used frozen).
    """

    def __init__(
        self,
        num_layer: int = 5,
        emb_dim: int = 300,
        JK: str = "last",
        drop_ratio: float = 0.0,
    ) -> None:
        super().__init__()
        if num_layer < 2:
            raise ValueError("num_layer must be >= 2")
        self.num_layer = num_layer
        self.emb_dim = emb_dim
        self.JK = JK
        self.drop_ratio = drop_ratio

        self.atom_encoder = AtomEncoder(emb_dim)
        self.gnns = nn.ModuleList(
            [GINConv(emb_dim, aggr="add") for _ in range(num_layer)]
        )
        self.batch_norms = nn.ModuleList(
            [nn.BatchNorm1d(emb_dim) for _ in range(num_layer)]
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> torch.Tensor:
        h = self.atom_encoder(x)
        h_list = [h]
        for layer in range(self.num_layer):
            h = self.gnns[layer](h_list[layer], edge_index, edge_attr)
            h = self.batch_norms[layer](h)
            if layer == self.num_layer - 1:
                h = F.dropout(h, self.drop_ratio, training=self.training)
            else:
                h = F.dropout(F.relu(h), self.drop_ratio, training=self.training)
            h_list.append(h)

        if self.JK == "last":
            return h_list[-1]
        if self.JK == "concat":
            return torch.cat(h_list, dim=1)
        if self.JK == "max":
            return torch.stack(h_list, dim=0).max(dim=0).values
        if self.JK == "sum":
            return torch.stack(h_list, dim=0).sum(dim=0)
        raise ValueError(f"unknown JK: {self.JK!r}")
