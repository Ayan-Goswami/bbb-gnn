"""
Day 7: Run the three mandatory GNN sanity checks before any real training:
  1. Output shape test: batch of B molecules -> logits shape [B] (including B=1 & [Na+])
  2. Permutation invariance test: scrambling atom indices & edge order on aspirin
     must NOT change the eval-mode logit.
  3. Overfit test: 200 training steps on 32 molecules (16 BBB+, 16 BBB-) must
     push BCE loss close to zero and reach ~100% accuracy.
"""

from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import MoleculeGraphDataset, collate_graphs
from graph_featurizer import smiles_to_graph
from model import BBBGNN, scatter_max, scatter_mean, scatter_sum


def test_scatter_helpers() -> None:
    """Verify scatter_sum, scatter_mean, and scatter_max on a tiny hand-checked example."""
    # Bucket 0: rows [-2.0, 1.0] and [-4.0, 5.0]
    # Bucket 1: row  [ 3.0, -1.0]
    src = torch.tensor([[-2.0, 1.0], [-4.0, 5.0], [3.0, -1.0]])
    idx = torch.tensor([0, 0, 1], dtype=torch.long)

    s_sum = scatter_sum(src, idx, dim_size=2)
    s_mean = scatter_mean(src, idx, dim_size=2)
    s_max = scatter_max(src, idx, dim_size=2)

    assert torch.allclose(s_sum, torch.tensor([[-6.0, 6.0], [3.0, -1.0]]))
    assert torch.allclose(s_mean, torch.tensor([[-3.0, 3.0], [3.0, -1.0]]))
    # Notice bucket 0 col 0 max is -2.0 (negative!), proving include_self=False works
    assert torch.allclose(s_max, torch.tensor([[-2.0, 5.0], [3.0, -1.0]]))
    print("=== 0. Scatter Helpers Hand-Check: PASSED ===")


def test_output_shape(dataset: MoleculeGraphDataset) -> None:
    """Test 1: Verify output tensor has exact shape [batch_size], including [Na+]."""
    torch.manual_seed(0)
    model = BBBGNN(hidden_dim=128, num_layers=4, dropout=0.2)
    model.eval()

    loader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate_graphs)
    batch = next(iter(loader))

    with torch.no_grad():
        logits = model(
            batch["x"], batch["edge_index"], batch["edge_attr"],
            batch["batch"], num_graphs=batch["num_graphs"]
        )
    assert logits.shape == (8,), f"Expected shape (8,), got {logits.shape}"
    assert not torch.isnan(logits).any(), "NaN detected in model output!"

    # Also verify a single zero-edge ion [Na+] outputs shape (1,) cleanly
    ion = smiles_to_graph("[Na+]")
    ion["y"] = 0.0
    ion["drug_id"] = "Na+"
    ion_batch = collate_graphs([ion])
    with torch.no_grad():
        ion_logit = model(
            ion_batch["x"], ion_batch["edge_index"], ion_batch["edge_attr"],
            ion_batch["batch"], num_graphs=1
        )
    assert ion_logit.shape == (1,), f"Expected shape (1,) for [Na+], got {ion_logit.shape}"

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("\n=== 1. Output Shape Test: PASSED ===")
    print(f"  Batch of 8 logits shape : {tuple(logits.shape)}")
    print(f"  Single [Na+] shape      : {tuple(ion_logit.shape)}")
    print(f"  Trainable parameters    : {n_params:,}")


def test_permutation_invariance() -> None:
    """
    Test 2: Randomly relabel every atom of aspirin AND shuffle its directed edges.
    In eval() mode, the GNN output must stay identical within floating-point tolerance.
    """
    torch.manual_seed(42)
    model = BBBGNN(hidden_dim=128, num_layers=4, dropout=0.2)
    model.eval()

    g = smiles_to_graph("CC(=O)Oc1ccccc1C(=O)O")  # Aspirin: 13 atoms, 26 directed edges
    n_atoms = g["num_atoms"]
    n_edges = g["edge_index"].size(1)
    batch_vec = torch.zeros(n_atoms, dtype=torch.long)

    with torch.no_grad():
        orig_logit = model(g["x"], g["edge_index"], g["edge_attr"], batch_vec, num_graphs=1)

    # Generate a random atom relabeling: new node i = old node perm[i]
    perm = torch.randperm(n_atoms)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(n_atoms)

    x_perm = g["x"][perm]
    edge_index_perm = inv_perm[g["edge_index"]]

    # Also randomly shuffle the order of edges
    edge_order = torch.randperm(n_edges)
    edge_index_perm = edge_index_perm[:, edge_order]
    edge_attr_perm = g["edge_attr"][edge_order]

    with torch.no_grad():
        perm_logit = model(x_perm, edge_index_perm, edge_attr_perm, batch_vec, num_graphs=1)

    diff = float((orig_logit - perm_logit).abs().max().item())
    assert diff < 1e-5, f"Permutation invariance FAILED! diff = {diff:.2e}"

    print("\n=== 2. Permutation Invariance Test: PASSED ===")
    print(f"  Original aspirin logit  : {orig_logit.item():.6f}")
    print(f"  Permuted aspirin logit  : {perm_logit.item():.6f}")
    print(f"  Absolute difference     : {diff:.2e} (< 1e-5)")


def test_overfit_32_molecules(dataset: MoleculeGraphDataset) -> None:
    """
    Test 3: Pick 32 balanced training molecules (16 BBB+, 16 BBB-) and run 200
    gradient steps. Loss must plunge close to zero, proving forward + backward work.
    """
    torch.manual_seed(0)

    pos_graphs = [g for g in dataset.graphs if g["y"] == 1.0][:16]
    neg_graphs = [g for g in dataset.graphs if g["y"] == 0.0][:16]
    mini_batch = collate_graphs(pos_graphs + neg_graphs)

    # Use dropout=0.0 for the pure memorization sanity check
    model = BBBGNN(hidden_dim=128, num_layers=4, dropout=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)
    criterion = nn.BCEWithLogitsLoss()

    print("\n=== 3. Overfit Test (32 Balanced Molecules, 200 Steps) ===")
    model.train()
    initial_loss = None

    for step in range(1, 201):
        optimizer.zero_grad()
        logits = model(
            mini_batch["x"],
            mini_batch["edge_index"],
            mini_batch["edge_attr"],
            mini_batch["batch"],
            num_graphs=mini_batch["num_graphs"],
        )
        loss = criterion(logits, mini_batch["y"])
        loss.backward()
        optimizer.step()

        if step == 1:
            initial_loss = loss.item()
        if step in (1, 50, 100, 150, 200):
            with torch.no_grad():
                preds = (torch.sigmoid(logits) >= 0.5).float()
                acc = (preds == mini_batch["y"]).float().mean().item()
            print(f"  Step {step:3d} | loss = {loss.item():.5f} | train_acc = {acc * 100:5.1f}%")

    final_loss = loss.item()
    assert final_loss < 0.05, f"Overfit test failed: final loss = {final_loss:.4f} (expected < 0.05)"
    print(f"  Overfit test PASSED! Loss dropped from {initial_loss:.4f} -> {final_loss:.5f}")


def main():
    test_scatter_helpers()
    train_ds = MoleculeGraphDataset(Path("data/splits/scaffold_train.csv"))
    test_output_shape(train_ds)
    test_permutation_invariance()
    test_overfit_32_molecules(train_ds)
    print("\nALL DAY 7 TESTS PASSED — YOUR FROM-SCRATCH GNN IS ALIVE!")


if __name__ == "__main__":
    main()