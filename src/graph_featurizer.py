"""
Day 5: Convert SMILES strings into PyTorch molecular graphs.

Each molecule becomes a dictionary containing:
  - x          : FloatTensor [num_atoms, ATOM_FEAT_DIM]  (node features)
  - edge_index : LongTensor  [2, num_directed_edges]     (source -> target indices)
  - edge_attr  : FloatTensor [num_directed_edges, BOND_FEAT_DIM] (edge features)
  - num_atoms  : int
  - smiles     : str
"""

from rdkit import Chem
import torch


# --- Vocabulary lists for one-hot encoding (last slot is always "Other/Unknown") ---
ATOM_ELEMENTS = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
ATOM_DEGREES = [0, 1, 2, 3, 4, 5]
ATOM_CHARGES = [-2, -1, 0, 1, 2]
ATOM_HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
ATOM_NUM_HS = [0, 1, 2, 3, 4]

BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

# Exact feature dimensions (computed automatically from the vocabularies above)
# Atom: (9+1) + (6+1) + (5+1) + (5+1) + (5+1) + 1 (aromatic) + 1 (in_ring) = 37
ATOM_FEAT_DIM = (
    (len(ATOM_ELEMENTS) + 1)
    + (len(ATOM_DEGREES) + 1)
    + (len(ATOM_CHARGES) + 1)
    + (len(ATOM_HYBRIDIZATIONS) + 1)
    + (len(ATOM_NUM_HS) + 1)
    + 2
)

# Bond: (4+1) + 1 (conjugated) + 1 (in_ring) = 7
BOND_FEAT_DIM = (len(BOND_TYPES) + 1) + 2


def one_hot_with_unknown(value, choices: list) -> list[float]:
    """
    Encode `value` as a one-hot list of length len(choices) + 1.
    If `value` is not in `choices`, set the final "Other" slot to 1.0.
    """
    vec = [0.0] * (len(choices) + 1)
    if value in choices:
        vec[choices.index(value)] = 1.0
    else:
        vec[-1] = 1.0
    return vec


def atom_features(atom: Chem.rdchem.Atom) -> list[float]:
    """Build a 37-dimensional binary feature vector for a single RDKit atom."""
    feats = []
    feats.extend(one_hot_with_unknown(atom.GetSymbol(), ATOM_ELEMENTS))
    feats.extend(one_hot_with_unknown(atom.GetDegree(), ATOM_DEGREES))
    feats.extend(one_hot_with_unknown(atom.GetFormalCharge(), ATOM_CHARGES))
    feats.extend(one_hot_with_unknown(atom.GetHybridization(), ATOM_HYBRIDIZATIONS))
    feats.extend(one_hot_with_unknown(atom.GetTotalNumHs(), ATOM_NUM_HS))
    feats.append(1.0 if atom.GetIsAromatic() else 0.0)
    feats.append(1.0 if atom.IsInRing() else 0.0)
    return feats


def bond_features(bond: Chem.rdchem.Bond) -> list[float]:
    """Build a 7-dimensional binary feature vector for a single RDKit bond."""
    feats = []
    feats.extend(one_hot_with_unknown(bond.GetBondType(), BOND_TYPES))
    feats.append(1.0 if bond.GetIsConjugated() else 0.0)
    feats.append(1.0 if bond.IsInRing() else 0.0)
    return feats


def smiles_to_graph(smiles: str) -> dict:
    """
    Convert a SMILES string into a molecular graph dictionary of PyTorch tensors.
    Handles single-atom ions (0 bonds) safely without crashing.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit could not parse SMILES: {smiles}")

    # 1. Node feature matrix x: shape [num_atoms, ATOM_FEAT_DIM]
    node_feats = [atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(node_feats, dtype=torch.float32)

    # 2. Directed edges (u -> v and v -> u for every bond) + edge features
    src_nodes = []
    dst_nodes = []
    edge_feats = []

    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        b_feat = bond_features(bond)

        # Direction 1: u -> v
        src_nodes.append(u)
        dst_nodes.append(v)
        edge_feats.append(b_feat)

        # Direction 2: v -> u
        src_nodes.append(v)
        dst_nodes.append(u)
        edge_feats.append(b_feat)

    # 3. Build edge_index & edge_attr (explicitly handle 0-edge molecules like [Na+])
    if len(src_nodes) == 0:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, BOND_FEAT_DIM), dtype=torch.float32)
    else:
        edge_index = torch.tensor([src_nodes, dst_nodes], dtype=torch.long)
        edge_attr = torch.tensor(edge_feats, dtype=torch.float32)

    return {
        "x": x,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "num_atoms": mol.GetNumAtoms(),
        "smiles": smiles,
    }