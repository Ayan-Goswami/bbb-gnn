"""
Day 8: Train one GNN seed (seed=0) on the locked scaffold split with early stopping,
plot training loss & validation AUROC to results/figures/02_learning_curves.png,
and record the first held-out scaffold test score.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt

from dataset import MoleculeGraphDataset
from metrics import format_metrics_table
from train_utils import train_single_seed


def plot_learning_curves(history: dict, best_epoch: int, save_path: Path) -> None:
    """Plot 2-panel learning curves: (1) Training BCE loss, (2) Validation AUROC."""
    epochs = history["epoch"]
    train_loss = history["train_loss"]
    val_auroc = history["val_auroc"]
    best_idx = epochs.index(best_epoch)
    best_auroc = val_auroc[best_idx]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Panel 1: Training loss
    ax = axes[0]
    ax.plot(epochs, train_loss, color="#264653", linewidth=2.0, label="Train BCE loss (weighted)")
    ax.axvline(best_epoch, color="#e76f51", linestyle="--", linewidth=1.4, label=f"Best epoch ({best_epoch})")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Loss")
    ax.set_title("Training Loss Curve (Seed 0)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)

    # Panel 2: Validation AUROC
    ax = axes[1]
    ax.plot(epochs, val_auroc, color="#2a9d8f", linewidth=2.0, label="Validation AUROC")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1.2, label="Random (0.50)")
    ax.axvline(best_epoch, color="#e76f51", linestyle="--", linewidth=1.4)
    ax.scatter([best_epoch], [best_auroc], color="#e76f51", s=55, zorder=5,
               label=f"Best val AUROC = {best_auroc:.4f}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation AUROC")
    ax.set_ylim(0.45, 1.0)
    ax.set_title("Validation AUROC & Early Stopping (Seed 0)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower right")

    plt.suptitle("BBB-GNN Single-Seed Training Dynamics (Scaffold Split)", fontsize=13, fontweight="bold")
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nSaved learning curves -> {save_path}")


def main():
    split_dir = Path("data/splits")
    print("Loading cached scaffold split graphs...")
    train_ds = MoleculeGraphDataset(split_dir / "scaffold_train.csv")
    valid_ds = MoleculeGraphDataset(split_dir / "scaffold_valid.csv")
    test_ds = MoleculeGraphDataset(split_dir / "scaffold_test.csv")
    print(f"Loaded: train={len(train_ds)}, valid={len(valid_ds)}, test={len(test_ds)}\n")

    # Train seed 0 with Day 8 roadmap settings
    result = train_single_seed(
        train_ds=train_ds,
        valid_ds=valid_ds,
        test_ds=test_ds,
        seed=0,
        hidden_dim=128,
        num_layers=4,
        dropout=0.2,
        lr=1e-3,
        weight_decay=1e-4,
        batch_size=64,
        max_epochs=150,
        patience=25,
        checkpoint_path=Path("results/checkpoints/gnn_day08_seed0.pt"),
        verbose=True,
    )

    # Save figure 02_learning_curves.png
    plot_learning_curves(
        result["history"],
        result["best_epoch"],
        Path("results/figures/02_learning_curves.png"),
    )

    # Save Day 8 summary JSON
    out_json = Path("results/day08_single_seed.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": result["seed"],
                "best_epoch": result["best_epoch"],
                "elapsed_sec": result["elapsed_sec"],
                "valid": result["valid_metrics"],
                "test": result["test_metrics"],
            },
            f,
            indent=2,
        )
    print(f"Saved metrics JSON    -> {out_json}\n")

    # Print side-by-side comparison with Day 4 baselines
    print("=== DAY 8 VALIDATION SCORE (Seed 0) ===")
    print(format_metrics_table({"GNN (Seed 0, scratch)": result["valid_metrics"]}))

    print("\n=== DAY 8 TEST SCORE vs DAY 4 BASELINES (Scaffold Split) ===")
    table_rows = {}
    baseline_path = Path("results/baseline_metrics.json")
    if baseline_path.exists():
        with open(baseline_path, "r", encoding="utf-8") as f:
            baselines = json.load(f)["test"]
        table_rows.update(baselines)
    table_rows["GNN (Seed 0, scratch)"] = result["test_metrics"]
    print(format_metrics_table(table_rows))


if __name__ == "__main__":
    main()
