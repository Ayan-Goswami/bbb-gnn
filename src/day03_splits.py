"""
Day 3: Compare Random vs Scaffold splits on BBB_Martins, measure scaffold
leakage between train and test, and cache the exact splits to data/splits/.
"""

from pathlib import Path
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from tdc.single_pred import ADME


def get_murcko_scaffold(smiles: str) -> str:
    """
    Compute the 2D Bemis-Murcko scaffold SMILES for a molecule.
    Returns an empty string "" for acyclic molecules (molecules with no rings).
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def analyze_split(name: str, splits: dict[str, pd.DataFrame]) -> dict:
    """
    Compute scaffolds for train/valid/test, measure train-test scaffold overlap,
    and print split diagnostics.
    """
    enriched = {}
    for part in ["train", "valid", "test"]:
        df = splits[part].copy()
        df["scaffold"] = df["Drug"].apply(get_murcko_scaffold)
        enriched[part] = df

    train_df = enriched["train"]
    valid_df = enriched["valid"]
    test_df = enriched["test"]

    # Build sets of unique NON-EMPTY scaffolds (ignoring acyclic molecules with "")
    train_scaffolds = set(s for s in train_df["scaffold"] if s != "")
    test_scaffolds = set(s for s in test_df["scaffold"] if s != "")

    # Set intersection (&) gives scaffolds present in BOTH train and test
    shared_scaffolds = train_scaffolds & test_scaffolds

    # Count how many TEST MOLECULES have a scaffold that also appeared in TRAIN
    test_mols_in_train_scaff = int(
        test_df["scaffold"].apply(lambda s: s in shared_scaffolds).sum()
    )
    test_acyclic = int((test_df["scaffold"] == "").sum())

    pct_shared_scaff = (
        100.0 * len(shared_scaffolds) / len(test_scaffolds)
        if test_scaffolds else 0.0
    )
    pct_test_mols_leaked = 100.0 * test_mols_in_train_scaff / len(test_df)

    print(f"\n=== {name.upper()} SPLIT ===")
    for part, df in enriched.items():
        pos_pct = 100.0 * (df["Y"] == 1).mean()
        n_uniq = df.loc[df["scaffold"] != "", "scaffold"].nunique()
        print(
            f"  {part.upper():5s} | n = {len(df):4d} | "
            f"BBB+ = {pos_pct:5.1f}% | unique ring scaffolds = {n_uniq:4d}"
        )

    print(f"  Test acyclic molecules (no rings)      : {test_acyclic}")
    print(
        f"  Shared unique scaffolds (train & test) : "
        f"{len(shared_scaffolds)} / {len(test_scaffolds)} ({pct_shared_scaff:.1f}%)"
    )
    print(
        f"  Test molecules sharing a train scaffold: "
        f"{test_mols_in_train_scaff} / {len(test_df)} ({pct_test_mols_leaked:.1f}%)"
    )

    return {
        "name": name,
        "enriched": enriched,
        "train_scaffolds": len(train_scaffolds),
        "test_scaffolds": len(test_scaffolds),
        "shared_scaffolds": len(shared_scaffolds),
        "pct_shared_scaff": pct_shared_scaff,
        "test_mols_leaked": test_mols_in_train_scaff,
        "test_total": len(test_df),
        "pct_test_mols_leaked": pct_test_mols_leaked,
    }


def save_splits(enriched: dict[str, pd.DataFrame], prefix: str, out_dir: Path) -> None:
    """Save train, valid, and test DataFrames to CSV files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for part, df in enriched.items():
        path = out_dir / f"{prefix}_{part}.csv"
        df.to_csv(path, index=False)
        print(f"  Saved: {path}")


def main():
    # 1. Quick visual example: see what Bemis-Murcko scaffolds actually look like
    print("=== Scaffold Examples ===")
    examples = [
        ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
        ("Phenytoin", "O=C1NC(=O)C(c2ccccc2)(c2ccccc2)N1"),
        ("Ethanol (acyclic)", "CCO"),
    ]
    for label, smi in examples:
        scaff = get_murcko_scaffold(smi)
        display_scaff = scaff if scaff else "<empty: no rings>"
        print(f"  {label:18s} | {smi:35s} -> {display_scaff}")

    # 2. Load dataset and generate both split types with a fixed random seed
    data = ADME(name="BBB_Martins")
    random_splits = data.get_split(method="random", seed=42)
    scaffold_splits = data.get_split(method="scaffold", seed=42)

    # 3. Audit scaffold overlap in both splits
    rand_stats = analyze_split("random", random_splits)
    scaff_stats = analyze_split("scaffold", scaffold_splits)

    # 4. Print a clean side-by-side comparison table for NOTES.md
    print("\n=== Leakage Comparison Summary (Copy into NOTES.md) ===")
    print(
        f"{'Split':10s} | {'Shared Unique Scaffolds':25s} | "
        f"{'Test Molecules with Train Scaffold':34s}"
    )
    print("-" * 76)
    for s in [rand_stats, scaff_stats]:
        col1 = f"{s['shared_scaffolds']}/{s['test_scaffolds']} ({s['pct_shared_scaff']:.1f}%)"
        col2 = f"{s['test_mols_leaked']}/{s['test_total']} ({s['pct_test_mols_leaked']:.1f}%)"
        print(f"{s['name']:10s} | {col1:25s} | {col2:34s}")

    # 5. Cache BOTH splits to data/splits/
    #    - scaffold_*.csv is our PRIMARY evaluation split (Days 4–12)
    #    - random_*.csv is saved for our secondary comparison on Day 10
    out_dir = Path("data/splits")
    print("\n=== Saving Cached Splits ===")
    save_splits(scaff_stats["enriched"], prefix="scaffold", out_dir=out_dir)
    save_splits(rand_stats["enriched"], prefix="random", out_dir=out_dir)
    print("\nDone! Primary split: data/splits/scaffold_*.csv")


if __name__ == "__main__":
    main()