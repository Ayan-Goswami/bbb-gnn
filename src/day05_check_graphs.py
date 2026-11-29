"""
Day 5: Verify smiles_to_graph on:
  1. Aspirin (13 heavy atoms, 13 bonds -> 26 directed edges)
  2. Single-atom ion [Na+] (1 atom, 0 edges -> must not crash)
  3. Every molecule across scaffold_train, scaffold_valid, and scaffold_test
  4. Draw aspirin with RDKit atom indices to inspect how indices map to structure.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D  # type: ignore
import torch

from graph_featurizer import ATOM_FEAT_DIM, BOND_FEAT_DIM, smiles_to_graph


def test_aspirin() -> dict:
    """Verify aspirin has 13 heavy atoms and 26 directed edges."""
    aspirin_smiles = "CC(=O)Oc1ccccc1C(=O)O"
    g = smiles_to_graph(aspirin_smiles)

    assert g["num_atoms"] == 13, f"Expected 13 atoms, got {g['num_atoms']}"
    assert g["x"].shape == (13, ATOM_FEAT_DIM), f"Unexpected x shape: {g['x'].shape}"
    assert g["edge_index"].shape == (2, 26), f"Expected (2, 26), got {g['edge_index'].shape}"
    assert g["edge_attr"].shape == (26, BOND_FEAT_DIM), f"Unexpected edge_attr: {g['edge_attr'].shape}"
    assert g["edge_index"].dtype == torch.long
    assert g["x"].dtype == torch.float32

    print("=== 1. Aspirin Test: PASSED ===")
    print(f"  SMILES     : {aspirin_smiles}")
    print(f"  x          : {tuple(g['x'].shape)} ({g['x'].dtype})")
    print(f"  edge_index : {tuple(g['edge_index'].shape)} ({g['edge_index'].dtype})")
    print(f"  edge_attr  : {tuple(g['edge_attr'].shape)} ({g['edge_attr'].dtype})")

    # Print the first 6 directed edges so you can trace them on the drawing
    pairs = list(zip(g["edge_index"][0].tolist(), g["edge_index"][1].tolist()))
    print(f"  First 6 directed edges (src -> dst): {pairs[:6]}")
    return g


def test_single_atom_ion() -> None:
    """Verify a zero-bond ion ([Na+]) produces valid empty edge tensors."""
    g = smiles_to_graph("[Na+]")

    assert g["num_atoms"] == 1
    assert g["x"].shape == (1, ATOM_FEAT_DIM)
    assert g["edge_index"].shape == (2, 0)
    assert g["edge_attr"].shape == (0, BOND_FEAT_DIM)
    assert g["edge_index"].dtype == torch.long

    print("\n=== 2. Single-Atom Ion [Na+] Edge-Case Test: PASSED ===")
    print(f"  x          : {tuple(g['x'].shape)}")
    print(f"  edge_index : {tuple(g['edge_index'].shape)}")
    print(f"  edge_attr  : {tuple(g['edge_attr'].shape)}")


def draw_molecule_with_indices(smiles: str, save_path: Path) -> None:
    """Draw a 2D structure with RDKit atom indices overlaid on every atom."""
    mol = Chem.MolFromSmiles(smiles)
    drawer = rdMolDraw2D.MolDraw2DCairo(550, 380)
    drawer.drawOptions().addAtomIndices = True
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_bytes(drawer.GetDrawingText())
    print(f"\n=== 3. Atom-Indexed Drawing Saved ===")
    print(f"  File: {save_path}")


def test_all_splits() -> None:
    """Convert every SMILES in scaffold train/valid/test and report graph stats."""
    split_dir = Path("data/splits")
    print("\n=== 4. Full Dataset Graph Conversion Check (Scaffold Splits) ===")

    total_mols = 0
    zero_edge_mols = []

    for part in ["train", "valid", "test"]:
        df = pd.read_csv(split_dir / f"scaffold_{part}.csv")
        atom_counts = []
        edge_counts = []

        for _, row in df.iterrows():
            g = smiles_to_graph(row["Drug"])
            n_atoms = g["num_atoms"]
            n_edges = g["edge_index"].shape[1]

            # Sanity checks on every single molecule
            assert g["x"].shape == (n_atoms, ATOM_FEAT_DIM)
            assert g["edge_attr"].shape == (n_edges, BOND_FEAT_DIM)
            assert not torch.isnan(g["x"]).any(), f"NaN in x for {row['Drug_ID']}"
            assert not torch.isnan(g["edge_attr"]).any(), f"NaN in edge_attr for {row['Drug_ID']}"
            if n_edges > 0:
                assert int(g["edge_index"].max()) < n_atoms

            atom_counts.append(n_atoms)
            edge_counts.append(n_edges)
            if n_edges == 0:
                zero_edge_mols.append((part, row["Drug_ID"], row["Drug"]))

        total_mols += len(df)
        print(
            f"  {part.upper():5s} | n = {len(df):4d} | "
            f"atoms: min={min(atom_counts):2d}, median={np.median(atom_counts):4.1f}, max={max(atom_counts):3d} | "
            f"dir_edges: min={min(edge_counts):2d}, median={np.median(edge_counts):5.1f}, max={max(edge_counts):3d}"
        )

    print(f"\n  ALL {total_mols} molecules converted with 0 failures and 0 NaNs!")
    if zero_edge_mols:
        print(f"  Zero-edge molecules found ({len(zero_edge_mols)}):")
        for part, drug_id, smi in zero_edge_mols:
            print(f"    [{part}] {drug_id}: {smi}")
    else:
        print("  Zero-edge molecules found in BBB_Martins: 0")


def main():
    print(f"Atom feature dim : {ATOM_FEAT_DIM}")
    print(f"Bond feature dim : {BOND_FEAT_DIM}\n")

    test_aspirin()
    test_single_atom_ion()
    draw_molecule_with_indices(
        "CC(=O)Oc1ccccc1C(=O)O",
        Path("results/figures/day05_aspirin_indices.png"),
    )
    test_all_splits()


if __name__ == "__main__":
    main()