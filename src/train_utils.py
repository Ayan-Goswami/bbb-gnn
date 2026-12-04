"""
Day 8+: Reusable training, evaluation, seeding, and checkpoint helpers for BBB-GNN.
Used by Day 8 (single seed), Day 9 (5-seed ensemble), and Day 10 (experiments).
"""

import copy
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import MoleculeGraphDataset, collate_graphs
from metrics import compute_metrics
from model import BBBGNN


def set_seed(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_pos_weight(dataset: MoleculeGraphDataset) -> torch.Tensor:
    """
    Compute pos_weight = num_neg / num_pos for BCEWithLogitsLoss so BBB+ and BBB-
    contribute equally to the training loss despite the ~3:1 class imbalance.
    """
    labels = [g["y"] for g in dataset.graphs]
    n_pos = sum(1 for y in labels if y == 1.0)
    n_neg = sum(1 for y in labels if y == 0.0)
    return torch.tensor([n_neg / n_pos], dtype=torch.float32)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Run one full training epoch and return the average per-molecule BCE loss."""
    model.train()
    total_loss = 0.0
    total_graphs = 0

    for batch in loader:
        optimizer.zero_grad()

        logits = model(
            batch["x"].to(device),
            batch["edge_index"].to(device),
            batch["edge_attr"].to(device),
            batch["batch"].to(device),
            num_graphs=batch["num_graphs"],
        )
        y = batch["y"].to(device)
        loss = criterion(logits, y)

        loss.backward()
        # Gradient clipping prevents rare sudden spikes / NaNs during CPU training
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        total_loss += loss.item() * batch["num_graphs"]
        total_graphs += batch["num_graphs"]

    return total_loss / total_graphs


@torch.no_grad()
def predict_probs(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Run inference in eval() mode and return (y_true, y_prob) NumPy arrays."""
    model.eval()
    all_y = []
    all_probs = []

    for batch in loader:
        logits = model(
            batch["x"].to(device),
            batch["edge_index"].to(device),
            batch["edge_attr"].to(device),
            batch["batch"].to(device),
            num_graphs=batch["num_graphs"],
        )
        probs = torch.sigmoid(logits).cpu().numpy()
        all_probs.append(probs)
        all_y.append(batch["y"].numpy())

    return np.concatenate(all_y), np.concatenate(all_probs)


def train_single_seed(
    train_ds: MoleculeGraphDataset,
    valid_ds: MoleculeGraphDataset,
    test_ds: MoleculeGraphDataset,
    seed: int = 0,
    hidden_dim: int = 128,
    num_layers: int = 4,
    dropout: float = 0.2,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 64,
    max_epochs: int = 150,
    patience: int = 25,
    checkpoint_path: Path | None = None,
    verbose: bool = True,
) -> dict:
    """
    Train one BBBGNN seed with early stopping on validation AUROC.
    Restores the best validation checkpoint and scores the test set ONCE.
    """
    set_seed(seed)
    device = torch.device("cpu")

    # Deterministic shuffling per seed via torch.Generator
    g_cpu = torch.Generator()
    g_cpu.manual_seed(seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_graphs,
        generator=g_cpu,
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_graphs,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_graphs,
    )

    model = BBBGNN(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    pos_weight = compute_pos_weight(train_ds).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_auroc = -1.0
    best_epoch = 0
    best_state = None
    epochs_no_improve = 0

    history = {
        "epoch": [],
        "train_loss": [],
        "val_auroc": [],
        "val_auprc": [],
        "val_mcc": [],
    }

    start_time = time.time()
    if verbose:
        print(
            f"=== Training BBBGNN | seed={seed} | layers={num_layers} | "
            f"hidden={hidden_dim} | dropout={dropout} | pos_weight={pos_weight.item():.3f} ==="
        )

    for epoch in range(1, max_epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_y, val_prob = predict_probs(model, valid_loader, device)
        val_metrics = compute_metrics(val_y, val_prob)
        val_auroc = val_metrics["auroc"]

        history["epoch"].append(epoch)
        history["train_loss"].append(float(train_loss))
        history["val_auroc"].append(float(val_auroc))
        history["val_auprc"].append(float(val_metrics["auprc"]))
        history["val_mcc"].append(float(val_metrics["mcc"]))

        improved = val_auroc > best_val_auroc + 1e-4
        if improved:
            best_val_auroc = val_auroc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
            marker = " *"
        else:
            epochs_no_improve += 1
            marker = ""

        if verbose and (epoch == 1 or epoch % 5 == 0 or improved):
            print(
                f"  Epoch {epoch:3d}/{max_epochs} | "
                f"train_loss = {train_loss:.4f} | "
                f"val_AUROC = {val_auroc:.4f} | "
                f"val_MCC = {val_metrics['mcc']:.4f}{marker}"
            )

        if epochs_no_improve >= patience:
            if verbose:
                print(
                    f"  -> Early stopping triggered at epoch {epoch} "
                    f"(no val_AUROC gain for {patience} epochs; best epoch = {best_epoch})."
                )
            break

    elapsed = time.time() - start_time

    # Restore best validation weights BEFORE touching the test set
    assert best_state is not None
    model.load_state_dict(best_state)

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "seed": seed,
                "best_epoch": best_epoch,
                "best_val_auroc": best_val_auroc,
                "config": {
                    "hidden_dim": hidden_dim,
                    "num_layers": num_layers,
                    "dropout": dropout,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "batch_size": batch_size,
                },
                "state_dict": best_state,
            },
            checkpoint_path,
        )

    # Final evaluation on valid and ONCE on held-out test
    val_y, val_prob = predict_probs(model, valid_loader, device)
    test_y, test_prob = predict_probs(model, test_loader, device)

    valid_metrics = compute_metrics(val_y, val_prob)
    test_metrics = compute_metrics(test_y, test_prob)

    if verbose:
        print(f"  Finished in {elapsed:.1f}s | Best epoch: {best_epoch} | Best val AUROC: {best_val_auroc:.4f}")

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "elapsed_sec": round(elapsed, 2),
        "history": history,
        "valid_metrics": valid_metrics,
        "test_metrics": test_metrics,
        "valid_probs": val_prob,
        "test_probs": test_prob,
    }
