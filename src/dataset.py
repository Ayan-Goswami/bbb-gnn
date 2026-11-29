"""
Day 6: PyTorch Dataset and custom collate function for batching molecular graphs.

Merges a list of variable-size molecular graphs into one large disconnected graph:
  - x          : FloatTensor [total_atoms, ATOM_FEAT_DIM]
  - edge_index : LongTensor  [2, total_edges]  (shifted by running atom offset)
  - edge_attr  : FloatTensor [total_edges, BOND_FEAT_DIM]
  - batch      : LongTensor  [total_atoms]     (maps each atom -> molecule index 0..B-1)
  - y          : FloatTensor [B]               (binary labels 0.0 / 1.0)
  - num_graphs : int                           (B, number of molecules in batch)
"""

from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import Dataset

from graph_featurizer import smiles_to_graph


class MoleculeGraphDataset(Dataset):
    """
    Loads a split CSV (Drug_ID, Drug, Y) and pre-converts every SMILES into
    a PyTorch molecular graph in memory.
    (BBB_Martins has ~2,000 molecules total, so pre-computing takes ~1 second
    and makes training epochs much faster on CPU.)
    """

    def __init__(self, csv_path: str | Path):
        df = pd.read_csv(csv_path)
        self.graphs: list[dict] = []

        for _, row in df.iterrows():
            graph = smiles_to_graph(row["Drug"])
            graph["y"] = float(row["Y"])
            graph["drug_id"] = str(row["Drug_ID"])
            self.graphs.append(graph)

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int) -> dict:
        return self.graphs[idx]


def collate_graphs(batch_list: list[dict]) -> dict:
    """
    Merge a list of molecular graph dicts into a single disconnected super-graph.
    """
    x_list = []
    edge_index_list = []
    edge_attr_list = []
    batch_vec_list = []
    y_list = []
    smiles_list = []
    drug_ids = []
    atom_counts = []

    atom_offset = 0  # Running total of atoms added so far

    for mol_idx, g in enumerate(batch_list):
        n_atoms = g["num_atoms"]

        x_list.append(g["x"])
        # Shift this molecule's edge indices so they point to its rows in the merged x
        edge_index_list.append(g["edge_index"] + atom_offset)
        edge_attr_list.append(g["edge_attr"])

        # Label every atom in this molecule with its index inside the batch (0 .. B-1)
        batch_vec_list.append(torch.full((n_atoms,), mol_idx, dtype=torch.long))

        y_list.append(g["y"])
        smiles_list.append(g["smiles"])
        drug_ids.append(g["drug_id"])
        atom_counts.append(n_atoms)

        atom_offset += n_atoms

    return {
        "x": torch.cat(x_list, dim=0),
        "edge_index": torch.cat(edge_index_list, dim=1),
        "edge_attr": torch.cat(edge_attr_list, dim=0),
        "batch": torch.cat(batch_vec_list, dim=0),
        "y": torch.tensor(y_list, dtype=torch.float32),
        "num_graphs": len(batch_list),
        "atom_counts": atom_counts,
        "smiles": smiles_list,
        "drug_ids": drug_ids,
    }