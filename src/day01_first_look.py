"""
Day 1: Verify PyTorch + RDKit and inspect the TDC BBB_Martins dataset.
"""

import torch
import rdkit
from rdkit import Chem
from tdc.single_pred import ADME


def main():
    # 1. Confirm library versions and CPU mode
    print("=== Environment Check ===")
    print(f"PyTorch version : {torch.__version__}")
    print(f"RDKit version   : {rdkit.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()} (False is expected on CPU)\n")

    # 2. Parse aspirin's SMILES string into an RDKit molecule object
    aspirin_smiles = "CC(=O)Oc1ccccc1C(=O)O"
    aspirin_mol = Chem.MolFromSmiles(aspirin_smiles)
    print(f"Aspirin parsed? : {aspirin_mol is not None} "
          f"({aspirin_mol.GetNumAtoms()} heavy atoms)\n")

    # 3. Download/load BBB_Martins (TDC saves the raw file inside ./data/)
    print("=== Loading TDC BBB_Martins ===")
    data = ADME(name="BBB_Martins")

    # 4. Get the default train / valid / test splits (returned as a Python dict)
    splits = data.get_split()

    # 5. Loop through each split and inspect its size and first 5 rows
    for split_name, df in splits.items():
        print(f"\n--- {split_name.upper()} SPLIT ---")
        print(f"Shape   : {df.shape[0]} rows x {df.shape[1]} columns")
        print(f"Columns : {list(df.columns)}")
        print(df.head())


if __name__ == "__main__":
    main()