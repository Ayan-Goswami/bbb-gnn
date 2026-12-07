"""
Day 9: Train a 5-seed BBB-GNN ensemble (seeds 0-4) on the locked scaffold split.

Saves:
  - results/checkpoints/gnn_seed{0..4}.pt  (best validation weights per seed)
  - results/config.json                    (hyperparameters & split metadata)
  - results/gnn_histories.json             (epoch-by-epoch train loss & val metrics)
  - results/gnn_test_preds.csv             (per-seed + ensemble test probabilities)
  - results/gnn_valid_preds.csv            (per-seed + ensemble valid probabilities)
  - results/gnn_metrics.json               (per-seed, mean ± std, and ensemble metrics)
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dataset import MoleculeGraphDataset
from metrics import compute_metrics
from train_utils import train_single_seed


METRIC_KEYS = ["auroc", "auprc", "balanced_accuracy", "mcc", "f1", "accuracy"]

CONFIG = {
    "split": "scaffold",
    "seeds": [0, 1, 2, 3, 4],
    "hidden_dim": 128,
    "num_layers": 4,
    "dropout": 0.2,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "batch_size": 64,
    "max_epochs": 150,
    "patience": 25,
}


def summarize_seeds(seed_metrics_list: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """
    Compute mean and sample standard deviation (ddof=1) across seeds for every metric.
    """
    summary = {}
    for key in METRIC_KEYS:
        vals = np.array([m[key] for m in seed_metrics_list], dtype=float)
        summary[key] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        }
    return summary


def print_comparison_table(
    baselines_test: dict[str, dict[str, float]],
    gnn_summary_test: dict[str, dict[str, float]],
    gnn_ensemble_test: dict[str, float],
) -> None:
    """Print an honest side-by-side table of Day 4 baselines vs Day 9 GNN results."""
    header = (
        f"{'Model':30s} | {'AUROC':>13s} | {'AUPRC':>13s} | "
        f"{'BalAcc':>13s} | {'MCC':>13s} | {'F1':>13s} | {'Acc':>13s}"
    )
    print(header)
    print("-" * len(header))

    # 1. Classical baselines (single deterministic numbers)
    for name, m in baselines_test.items():
        print(
            f"{name:30s} | "
            f"{m['auroc']:13.4f} | {m['auprc']:13.4f} | "
            f"{m['balanced_accuracy']:13.4f} | {m['mcc']:13.4f} | "
            f"{m['f1']:13.4f} | {m['accuracy']:13.4f}"
        )

    print("-" * len(header))

    # 2. GNN 5-seed mean ± std
    cells = [
        f"{gnn_summary_test[k]['mean']:.4f}±{gnn_summary_test[k]['std']:.4f}"
        for k in METRIC_KEYS
    ]
    print(
        f"{'GNN (5-seed mean ± std)':30s} | "
        + " | ".join(f"{c:>13s}" for c in cells)
    )

    # 3. GNN 5-seed probability ensemble
    print(
        f"{'GNN (5-seed ensemble)':30s} | "
        f"{gnn_ensemble_test['auroc']:13.4f} | {gnn_ensemble_test['auprc']:13.4f} | "
        f"{gnn_ensemble_test['balanced_accuracy']:13.4f} | {gnn_ensemble_test['mcc']:13.4f} | "
        f"{gnn_ensemble_test['f1']:13.4f} | {gnn_ensemble_test['accuracy']:13.4f}"
    )


def main():
    split_dir = Path("data/splits")
    results_dir = Path("results")
    ckpt_dir = results_dir / "checkpoints"
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save config.json up front so the exact setup is recorded
    config_path = results_dir / "config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(CONFIG, f, indent=2)
    print(f"Saved config -> {config_path}")

    # 2. Load cached scaffold split graphs once (reused across all 5 seeds)
    print("Loading cached scaffold split graphs...")
    train_df = pd.read_csv(split_dir / "scaffold_train.csv")
    valid_df = pd.read_csv(split_dir / "scaffold_valid.csv")
    test_df = pd.read_csv(split_dir / "scaffold_test.csv")

    train_ds = MoleculeGraphDataset(split_dir / "scaffold_train.csv")
    valid_ds = MoleculeGraphDataset(split_dir / "scaffold_valid.csv")
    test_ds = MoleculeGraphDataset(split_dir / "scaffold_test.csv")

    y_valid = valid_df["Y"].to_numpy(dtype=int)
    y_test = test_df["Y"].to_numpy(dtype=int)
    print(f"Loaded: train={len(train_ds)}, valid={len(valid_ds)}, test={len(test_ds)}\n")

    # Prepare DataFrames to store per-seed + ensemble probabilities
    valid_preds_df = pd.DataFrame({
        "Drug_ID": valid_df["Drug_ID"],
        "Drug": valid_df["Drug"],
        "Y": y_valid,
    })
    test_preds_df = pd.DataFrame({
        "Drug_ID": test_df["Drug_ID"],
        "Drug": test_df["Drug"],
        "Y": y_test,
    })

    per_seed_valid = []
    per_seed_test = []
    per_seed_meta = []
    histories = {}
    valid_prob_matrix = []
    test_prob_matrix = []

    total_start = time.time()

    # 3. Train seeds 0..4 sequentially
    for seed in CONFIG["seeds"]:
        print(f"\n{'=' * 72}")
        print(f"STARTING SEED {seed} ({seed + 1}/{len(CONFIG['seeds'])})")
        print(f"{'=' * 72}")

        res = train_single_seed(
            train_ds=train_ds,
            valid_ds=valid_ds,
            test_ds=test_ds,
            seed=seed,
            hidden_dim=CONFIG["hidden_dim"],
            num_layers=CONFIG["num_layers"],
            dropout=CONFIG["dropout"],
            lr=CONFIG["lr"],
            weight_decay=CONFIG["weight_decay"],
            batch_size=CONFIG["batch_size"],
            max_epochs=CONFIG["max_epochs"],
            patience=CONFIG["patience"],
            checkpoint_path=ckpt_dir / f"gnn_seed{seed}.pt",
            verbose=True,
        )

        per_seed_valid.append(res["valid_metrics"])
        per_seed_test.append(res["test_metrics"])
        per_seed_meta.append({
            "seed": seed,
            "best_epoch": res["best_epoch"],
            "elapsed_sec": res["elapsed_sec"],
            "valid": res["valid_metrics"],
            "test": res["test_metrics"],
        })
        histories[f"seed_{seed}"] = {
            "best_epoch": res["best_epoch"],
            "history": res["history"],
        }

        valid_preds_df[f"prob_seed{seed}"] = res["valid_probs"]
        test_preds_df[f"prob_seed{seed}"] = res["test_probs"]
        valid_prob_matrix.append(res["valid_probs"])
        test_prob_matrix.append(res["test_probs"])

        print(
            f"  Seed {seed} Summary | "
            f"val_AUROC={res['valid_metrics']['auroc']:.4f} | "
            f"test_AUROC={res['test_metrics']['auroc']:.4f} | "
            f"test_MCC={res['test_metrics']['mcc']:.4f}"
        )

    total_elapsed = time.time() - total_start

    # 4. Compute 5-seed ensemble (mean of the 5 probability vectors)
    valid_ens_prob = np.mean(np.stack(valid_prob_matrix, axis=0), axis=0)
    test_ens_prob = np.mean(np.stack(test_prob_matrix, axis=0), axis=0)

    valid_preds_df["prob_ensemble"] = valid_ens_prob
    test_preds_df["prob_ensemble"] = test_ens_prob

    valid_summary = summarize_seeds(per_seed_valid)
    test_summary = summarize_seeds(per_seed_test)
    valid_ensemble_metrics = compute_metrics(y_valid, valid_ens_prob)
    test_ensemble_metrics = compute_metrics(y_test, test_ens_prob)

    # 5. Save histories, predictions, and gnn_metrics.json
    histories_path = results_dir / "gnn_histories.json"
    with open(histories_path, "w", encoding="utf-8") as f:
        json.dump(histories, f, indent=2)

    valid_preds_path = results_dir / "gnn_valid_preds.csv"
    test_preds_path = results_dir / "gnn_test_preds.csv"
    valid_preds_df.to_csv(valid_preds_path, index=False)
    test_preds_df.to_csv(test_preds_path, index=False)

    gnn_metrics_payload = {
        "split": CONFIG["split"],
        "config": CONFIG,
        "total_elapsed_sec": round(total_elapsed, 2),
        "per_seed": per_seed_meta,
        "valid_mean_std": valid_summary,
        "valid_ensemble": valid_ensemble_metrics,
        "test_mean_std": test_summary,
        "test_ensemble": test_ensemble_metrics,
    }
    metrics_path = results_dir / "gnn_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(gnn_metrics_payload, f, indent=2)

    # 6. Print per-seed breakdown + final side-by-side table vs baselines
    print(f"\n{'=' * 72}")
    print(f"ALL 5 SEEDS COMPLETE in {total_elapsed / 60:.1f} minutes")
    print(f"{'=' * 72}")

    print("\n=== PER-SEED BREAKDOWN (Scaffold Split) ===")
    print(
        f"{'Seed':6s} | {'BestEp':>6s} | {'Val AUROC':>9s} | "
        f"{'Test AUROC':>10s} | {'Test AUPRC':>10s} | {'Test BalAcc':>11s} | {'Test MCC':>8s}"
    )
    print("-" * 76)
    for row in per_seed_meta:
        v, t = row["valid"], row["test"]
        print(
            f"seed {row['seed']} | {row['best_epoch']:6d} | {v['auroc']:9.4f} | "
            f"{t['auroc']:10.4f} | {t['auprc']:10.4f} | "
            f"{t['balanced_accuracy']:11.4f} | {t['mcc']:8.4f}"
        )

    print("\n=== VALIDATION SUMMARY (5 Seeds + Ensemble) ===")
    print(
        f"  5-seed mean ± std | AUROC: {valid_summary['auroc']['mean']:.4f} ± {valid_summary['auroc']['std']:.4f} | "
        f"MCC: {valid_summary['mcc']['mean']:.4f} ± {valid_summary['mcc']['std']:.4f}"
    )
    print(
        f"  5-seed ensemble   | AUROC: {valid_ensemble_metrics['auroc']:.4f} | "
        f"MCC: {valid_ensemble_metrics['mcc']:.4f}"
    )

    print("\n=== HONEST TEST COMPARISON: GNN vs CLASSICAL BASELINES (Scaffold Split) ===")
    baselines_test = {}
    baseline_path = results_dir / "baseline_metrics.json"
    if baseline_path.exists():
        with open(baseline_path, "r", encoding="utf-8") as f:
            baselines_test = json.load(f)["test"]

    print_comparison_table(baselines_test, test_summary, test_ensemble_metrics)

    print(f"\nSaved artifacts:")
    print(f"  - {config_path}")
    print(f"  - {metrics_path}")
    print(f"  - {histories_path}")
    print(f"  - {valid_preds_path}")
    print(f"  - {test_preds_path}")
    print(f"  - {ckpt_dir}\\gnn_seed0..4.pt (git-ignored)")


if __name__ == "__main__":
    main()
