"""
Day 6: Verify MoleculeGraphDataset, collate_graphs, and PyTorch DataLoader.

Runs the 3 required assertions on a batch of 3 molecules:
  1. Row count of x equals total number of atoms across the 3 molecules.
  2. Largest value in edge_index is strictly below total atom count.
  3. Counts of 0, 1, 2 in the batch vector match each molecule's exact atom count.
Also verifies batching works safely when a 0-edge ion ([Na+]) is mixed in.
"""

from pathlib import Path
import torch
from torch.utils.data import DataLoader

from dataset import MoleculeGraphDataset, collate_graphs
from graph_featurizer import smiles_to_graph


def test_batch_of_three(dataset: MoleculeGraphDataset) -> None:
    """Pull one batch of 3 molecules and verify all three Day 6 assertions."""
    loader = DataLoader(
        dataset,
        batch_size=3,
        shuffle=False,
        collate_fn=collate_graphs,
    )
    batch = next(iter(loader))

    # Expected sizes of the first 3 individual molecules
    expected_sizes = [dataset[i]["num_atoms"] for i in range(3)]
    expected_total_atoms = sum(expected_sizes)
    expected_total_edges = sum(dataset[i]["edge_index"].shape[1] for i in range(3))

    # --- Assertion 1: row count of x equals total atoms ---
    assert batch["x"].shape[0] == expected_total_atoms, (
        f"Row count mismatch: {batch['x'].shape[0]} vs {expected_total_atoms}"
    )

    # --- Assertion 2: largest index in edge_index is strictly below total atoms ---
    max_edge_idx = int(batch["edge_index"].max())
    assert max_edge_idx < expected_total_atoms, (
        f"Out-of-bounds edge index: {max_edge_idx} >= {expected_total_atoms}"
    )

    # --- Assertion 3: counts in batch vector match each molecule's atom count ---
    actual_counts = torch.bincount(batch["batch"], minlength=3).tolist()
    assert actual_counts == expected_sizes, (
        f"Batch vector counts {actual_counts} != expected {expected_sizes}"
    )

    # Bonus check: total directed edges preserved
    assert batch["edge_index"].shape == (2, expected_total_edges)
    assert batch["edge_attr"].shape[0] == expected_total_edges
    assert batch["y"].shape == (3,)

    print("=== 1. Batch of 3 Molecules Test: ALL 3 ASSERTIONS PASSED ===")
    print(f"  Molecule IDs      : {batch['drug_ids']}")
    print(f"  Individual atoms  : {expected_sizes} (sum = {expected_total_atoms})")
    print(f"  Merged x          : {tuple(batch['x'].shape)}")
    print(f"  Merged edge_index : {tuple(batch['edge_index'].shape)} (max idx = {max_edge_idx})")
    print(f"  Merged edge_attr  : {tuple(batch['edge_attr'].shape)}")
    print(f"  Batch vector size : {tuple(batch['batch'].shape)} -> counts = {actual_counts}")
    print(f"  Labels y          : {batch['y'].tolist()}")


def test_mixed_zero_edge_batch() -> None:
    """Verify a batch mixing normal molecules and a 0-edge ion ([Na+]) shifts cleanly."""
    samples = [
        ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O", 1.0),   # 13 atoms, 26 edges
        ("SodiumIon", "[Na+]", 0.0),                 #  1 atom,   0 edges
        ("Ethanol", "CCO", 1.0),                     #  3 atoms,  4 edges
    ]
    graphs = []
    for name, smi, label in samples:
        g = smiles_to_graph(smi)
        g["y"] = label
        g["drug_id"] = name
        graphs.append(g)

    batch = collate_graphs(graphs)

    assert batch["x"].shape[0] == 17
    assert batch["edge_index"].shape == (2, 30)
    assert int(batch["edge_index"].max()) == 16  # Ethanol atoms are shifted to 14, 15, 16
    assert torch.bincount(batch["batch"]).tolist() == [13, 1, 3]

    print("\n=== 2. Mixed Zero-Edge Ion Batch Test: PASSED ===")
    print(f"  Atom counts : [13, 1, 3] -> total = {batch['x'].shape[0]}")
    print(f"  Ethanol's shifted edge_index tail : {batch['edge_index'][:, -4:].tolist()}")


def test_full_epoch_loader(dataset: MoleculeGraphDataset) -> None:
    """Iterate across the full training set with batch_size=64 and verify every batch."""
    loader = DataLoader(
        dataset,
        batch_size=64,
        shuffle=True,
        collate_fn=collate_graphs,
    )
    seen_molecules = 0
    for batch in loader:
        total_atoms = batch["x"].shape[0]
        assert batch["batch"].shape[0] == total_atoms
        if batch["edge_index"].shape[1] > 0:
            assert int(batch["edge_index"].max()) < total_atoms
        assert torch.bincount(batch["batch"], minlength=batch["num_graphs"]).tolist() == batch["atom_counts"]
        seen_molecules += batch["num_graphs"]

    assert seen_molecules == len(dataset)
    print("\n=== 3. Full Epoch Shuffled DataLoader Check (batch_size=64): PASSED ===")
    print(f"  Total batches   : {len(loader)}")
    print(f"  Total molecules : {seen_molecules}")


def main():
    train_csv = Path("data/splits/scaffold_train.csv")
    print(f"Loading training dataset from {train_csv}...")
    train_ds = MoleculeGraphDataset(train_csv)
    print(f"Loaded {len(train_ds)} molecular graphs.\n")

    test_batch_of_three(train_ds)
    test_mixed_zero_edge_batch()
    test_full_epoch_loader(train_ds)


if __name__ == "__main__":
    main()