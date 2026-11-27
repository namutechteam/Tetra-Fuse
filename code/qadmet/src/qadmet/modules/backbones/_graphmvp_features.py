"""SMILES → PyG Data converter (OGB 9-d atom / 3-d bond features).

A direct port of ``mol_to_graph_data_obj_simple`` from
GraphMVP/src_regression/datasets_complete_feature/molecule_datasets.py:18-59.
The input feature spec (OGB ``atom_to_feature_vector`` / ``bond_to_feature_vector``) must match
exactly the ``AtomEncoder`` / ``BondEncoder`` of the pretrained weights for the weights to be meaningful.

The graphmvp backbone's input is a ``torch_geometric.data.Batch`` (a bundle of Data objects) created
on the fly from SMILES during collate. There is no heavy 3D conversion such as ETKDG, so the on-the-fly
conversion cost is small — unlike UniMol2, no LMDB precompute is needed.
"""

from __future__ import annotations

import numpy as np
import torch
from ogb.utils.features import atom_to_feature_vector, bond_to_feature_vector
from rdkit import Chem
from torch_geometric.data import Data

# RDKit almost never produces a mol with 0 atoms, but defensively: such mols are marked as None in the
# graphmvp_data slot, and collate handles them with a placeholder + presence mask.

_BOND_FEAT_DIM = 3
_ATOM_FEAT_DIM = 9


def _empty_data() -> Data:
    """Placeholder Data with 0 bonds and 1 atom — used to fill invalid-sample slots during collate.

    The forward pass blocks it through the presence mask, so its output is never used. To protect
    the BatchNorm statistics, a dummy with at least 1 atom (all feature indices 0) is inserted.
    """
    x = torch.zeros((1, _ATOM_FEAT_DIM), dtype=torch.long)
    edge_index = torch.empty((2, 0), dtype=torch.long)
    edge_attr = torch.empty((0, _BOND_FEAT_DIM), dtype=torch.long)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def smiles_to_pyg_data(smi: str) -> Data | None:
    """SMILES → PyG Data with OGB 9-d atom / 3-d bond features.

    Returns:
        ``Data(x=(N, 9), edge_index=(2, E), edge_attr=(E, 3))`` (long).
        Invalid / atom-less SMILES return ``None``.
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    atoms = mol.GetAtoms()
    if len(atoms) == 0:
        return None
    atom_features = [atom_to_feature_vector(a) for a in atoms]
    x = torch.tensor(np.asarray(atom_features), dtype=torch.long)

    if len(mol.GetBonds()) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, _BOND_FEAT_DIM), dtype=torch.long)
    else:
        edges: list[tuple[int, int]] = []
        edge_features: list[list[int]] = []
        for bond in mol.GetBonds():
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            f = bond_to_feature_vector(bond)
            edges.append((i, j))
            edge_features.append(f)
            edges.append((j, i))
            edge_features.append(f)
        edge_index = torch.tensor(np.asarray(edges).T, dtype=torch.long)
        edge_attr = torch.tensor(np.asarray(edge_features), dtype=torch.long)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def smiles_batch_to_pyg(smiles: list[str]) -> tuple["object", torch.Tensor]:
    """SMILES list → (PyG Batch, present_mask).

    Returns:
        - batch: ``torch_geometric.data.Batch`` — invalid samples are 1-atom placeholders.
        - present_mask: ``(B,) bool`` — False where RDKit parsing or the atom-count check fails.

    Why placeholder:
        Batch.from_data_list accepts 0-node Data, but BatchNorm statistics can become unstable in
        that case, so a 1-atom dummy is safer. In any case, fusion blocks the alpha of that modality
        via the presence mask.
    """
    from torch_geometric.data import Batch

    data_list: list[Data] = []
    flags: list[bool] = []
    for smi in smiles:
        d = smiles_to_pyg_data(smi)
        if d is None:
            data_list.append(_empty_data())
            flags.append(False)
        else:
            data_list.append(d)
            flags.append(True)
    batch = Batch.from_data_list(data_list)
    return batch, torch.tensor(flags, dtype=torch.bool)
