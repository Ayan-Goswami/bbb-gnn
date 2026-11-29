"""
Day 2: Exploratory Data Analysis (EDA) on TDC BBB_Martins.
- Verifies that every SMILES string parses with RDKit.
- Reports split sizes and BBB+ class balance.
- Computes 6 physicochemical descriptors (TPSA, logP, MW, HBD, HBA, RotBonds).
- Saves a 3-panel overview figure to results/figures/01_dataset_overview.png.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Descriptors
from tdc.single_pred import ADME


DESCRIPTOR_NAMES = ["TPSA", "logP", "MW", "HBD", "HBA", "RotBonds"]


def compute_descriptors(smiles: str) -> dict | None:
    """
    Convert a SMILES string into an RDKit molecule and compute 6 descriptors.
    Returns None if RDKit cannot parse the SMILES string.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    return {
        "TPSA": Descriptors.TPSA(mol),
        "logP": Descriptors.MolLogP(mol),
        "MW": Descriptors.MolWt(mol),
        "HBD": Descriptors.NumHDonors(mol),
        "HBA": Descriptors.NumHAcceptors(mol),
        "RotBonds": Descriptors.NumRotatableBonds(mol),
    }


def make_overview_figure(df: pd.DataFrame, save_path: Path) -> None:
    """
    Create a 3-panel dataset overview plot:
      1. Class balance per split (train / valid / test)
      2. TPSA distribution by class with the 90 A^2 CNS rule-of-thumb line
      3. Molecular Weight vs TPSA scatter plot by class
    """
    # Colorblind-friendly palette
    color_pos = "#2a9d8f"  # Teal  -> BBB+ (1)
    color_neg = "#e76f51"  # Coral -> BBB- (0)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # --- Panel 1: Class balance by split ---
    ax = axes[0]
    split_order = ["train", "valid", "test"]
    pos_counts = []
    neg_counts = []

    for s in split_order:
        sub = df[df["split"] == s]
        pos_counts.append((sub["Y"] == 1).sum())
        neg_counts.append((sub["Y"] == 0).sum())

    x = np.arange(len(split_order))
    width = 0.36
    bars_pos = ax.bar(x - width / 2, pos_counts, width, label="BBB+ (1)", color=color_pos)
    bars_neg = ax.bar(x + width / 2, neg_counts, width, label="BBB- (0)", color=color_neg)

    # Label each bar with its exact count
    for bar in list(bars_pos) + list(bars_neg):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 15,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in split_order])
    ax.set_ylabel("Number of molecules")
    ax.set_title("Class Balance by Split")
    ax.set_ylim(0, max(pos_counts) * 1.15)
    ax.legend(frameon=False)

    # --- Panel 2: TPSA histogram by class ---
    ax = axes[1]
    tpsa_cap = 250.0  # Cap display axis so a few huge outliers don't squish the plot
    pos_tpsa = df.loc[df["Y"] == 1, "TPSA"]
    neg_tpsa = df.loc[df["Y"] == 0, "TPSA"]
    n_tpsa_outliers = int((df["TPSA"] > tpsa_cap).sum())

    bins = np.linspace(0, tpsa_cap, 36)
    ax.hist(
        pos_tpsa, bins=bins, density=True, alpha=0.55,
        color=color_pos, edgecolor="white", label="BBB+ (1)"
    )
    ax.hist(
        neg_tpsa, bins=bins, density=True, alpha=0.55,
        color=color_neg, edgecolor="white", label="BBB- (0)"
    )
    ax.axvline(90, color="#264653", linestyle="--", linewidth=1.8, label="90 Å² rule")

    ax.set_xlim(0, tpsa_cap)
    ax.set_xlabel("TPSA (Å²)")
    ax.set_ylabel("Density")
    ax.set_title(f"TPSA Distribution (>{int(tpsa_cap)} Å² omitted: {n_tpsa_outliers})")
    ax.legend(frameon=False)

    # --- Panel 3: Molecular Weight vs TPSA scatter ---
    ax = axes[2]
    mw_cap = 1000.0
    n_scatter_outliers = int(((df["TPSA"] > tpsa_cap) | (df["MW"] > mw_cap)).sum())

    neg_df = df[df["Y"] == 0]
    pos_df = df[df["Y"] == 1]

    # Plot BBB+ first, then BBB- on top so the smaller class stays visible
    ax.scatter(
        pos_df["MW"], pos_df["TPSA"],
        s=14, alpha=0.35, color=color_pos, edgecolors="none", label="BBB+ (1)"
    )
    ax.scatter(
        neg_df["MW"], neg_df["TPSA"],
        s=16, alpha=0.55, color=color_neg, edgecolors="none", label="BBB- (0)"
    )
    ax.axhline(90, color="#264653", linestyle="--", linewidth=1.5, label="TPSA = 90 Å²")

    ax.set_xlim(0, mw_cap)
    ax.set_ylim(0, tpsa_cap)
    ax.set_xlabel("Molecular Weight (Da)")
    ax.set_ylabel("TPSA (Å²)")
    ax.set_title(f"MW vs TPSA (outside view: {n_scatter_outliers})")
    ax.legend(frameon=False, loc="upper left")

    plt.suptitle("BBB_Martins Dataset Overview (n = {:,})".format(len(df)), fontsize=13, fontweight="bold")
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"\nSaved figure to: {save_path}")


def main():
    # 1. Load BBB_Martins splits from TDC
    data = ADME(name="BBB_Martins")
    splits = data.get_split()

    print("=== 1. Split Counts, Class Balance & SMILES Parsing ===")
    all_frames = []
    invalid_rows = []

    for split_name in ["train", "valid", "test"]:
        df = splits[split_name].copy()
        df["split"] = split_name

        # Compute RDKit descriptors for every SMILES string
        desc_list = []
        valid_mask = []
        for idx, row in df.iterrows():
            res = compute_descriptors(row["Drug"])
            if res is None:
                valid_mask.append(False)
                invalid_rows.append((split_name, row["Drug_ID"], row["Drug"]))
            else:
                valid_mask.append(True)
                desc_list.append(res)

        n_total = len(df)
        n_invalid = valid_mask.count(False)
        n_pos = int((df["Y"] == 1).sum())
        pct_pos = 100.0 * n_pos / n_total

        print(
            f"{split_name.upper():5s} | total: {n_total:4d} | "
            f"BBB+: {n_pos:4d} ({pct_pos:5.1f}%) | "
            f"BBB-: {n_total - n_pos:3d} ({100 - pct_pos:5.1f}%) | "
            f"invalid SMILES: {n_invalid}"
        )

        # Attach descriptor columns to valid rows
        valid_df = df.loc[valid_mask].reset_index(drop=True)
        desc_df = pd.DataFrame(desc_list)
        merged = pd.concat([valid_df, desc_df], axis=1)
        all_frames.append(merged)

    full_df = pd.concat(all_frames, ignore_index=True)

    # Overall summary
    total_pos = int((full_df["Y"] == 1).sum())
    print("-" * 72)
    print(
        f"ALL   | total: {len(full_df):4d} | "
        f"BBB+: {total_pos:4d} ({100 * total_pos / len(full_df):5.1f}%) | "
        f"BBB-: {len(full_df) - total_pos:3d} ({100 * (len(full_df) - total_pos) / len(full_df):5.1f}%) | "
        f"invalid SMILES: {len(invalid_rows)}"
    )

    if invalid_rows:
        print("\nFailed SMILES strings:")
        for split_name, drug_id, smi in invalid_rows:
            print(f"  [{split_name}] {drug_id}: {smi}")

    # 2. Compare descriptor medians and means between BBB+ and BBB-
    print("\n=== 2. Descriptor Summary by Class (Median | Mean) ===")
    print(f"{'Descriptor':10s} | {'BBB+ median (mean)':>22s} | {'BBB- median (mean)':>22s}")
    print("-" * 62)
    for col in DESCRIPTOR_NAMES:
        pos_vals = full_df.loc[full_df["Y"] == 1, col]
        neg_vals = full_df.loc[full_df["Y"] == 0, col]
        print(
            f"{col:10s} | "
            f"{pos_vals.median():8.2f} ({pos_vals.mean():8.2f}) | "
            f"{neg_vals.median():8.2f} ({neg_vals.mean():8.2f})"
        )

    # 3. Quick sanity check: fraction of molecules under the 90 A^2 TPSA rule
    under_90 = full_df["TPSA"] <= 90
    pos_rate_under = 100.0 * full_df.loc[under_90, "Y"].mean()
    pos_rate_over = 100.0 * full_df.loc[~under_90, "Y"].mean()
    print("\n=== 3. TPSA 90 Å² Rule-of-Thumb Check ===")
    print(f"TPSA <= 90 Å² : {under_90.sum():4d} molecules -> {pos_rate_under:5.1f}% are BBB+")
    print(f"TPSA >  90 Å² : {(~under_90).sum():4d} molecules -> {pos_rate_over:5.1f}% are BBB+")

    # 4. Generate and save the overview plot
    fig_path = Path("results/figures/01_dataset_overview.png")
    make_overview_figure(full_df, fig_path)


if __name__ == "__main__":
    main()