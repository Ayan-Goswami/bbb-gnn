"""
Day 4: Train and evaluate three classical scikit-learn baselines on the
locked scaffold split:
  1. Logistic Regression on TPSA only
  2. Random Forest on 6 RDKit descriptors
  3. Random Forest on Morgan fingerprint count vectors (radius=2, 2048 bits)

Saves test/valid metrics to results/baseline_metrics.json and test
probabilities to results/baseline_test_preds.csv (used on Day 11 for ROC/PR curves).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from metrics import compute_metrics, format_metrics_table


DESCRIPTOR_NAMES = ["TPSA", "logP", "MW", "HBD", "HBA", "RotBonds"]
RANDOM_SEED = 42


def featurize_smiles(smiles_list: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a list of SMILES strings into:
      - X_desc: shape (N, 6) array of physicochemical descriptors
      - X_morgan: shape (N, 2048) array of Morgan fingerprint counts (radius=2)
    """
    # Modern RDKit generator (avoids deprecated GetMorganFingerprintAsBitVect warnings)
    morgan_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    desc_rows = []
    morgan_rows = []

    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"Failed to parse SMILES: {smi}")

        desc_rows.append([
            Descriptors.TPSA(mol),
            Descriptors.MolLogP(mol),
            Descriptors.MolWt(mol),
            Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol),
            Descriptors.NumRotatableBonds(mol),
        ])
        morgan_rows.append(morgan_gen.GetCountFingerprintAsNumPy(mol))

    X_desc = np.asarray(desc_rows, dtype=np.float32)
    X_morgan = np.asarray(morgan_rows, dtype=np.float32)
    return X_desc, X_morgan


def main():
    # 1. Load locked scaffold splits created on Day 3
    split_dir = Path("data/splits")
    train_df = pd.read_csv(split_dir / "scaffold_train.csv")
    valid_df = pd.read_csv(split_dir / "scaffold_valid.csv")
    test_df = pd.read_csv(split_dir / "scaffold_test.csv")

    y_train = train_df["Y"].to_numpy(dtype=int)
    y_valid = valid_df["Y"].to_numpy(dtype=int)
    y_test = test_df["Y"].to_numpy(dtype=int)

    # 2. Compute features (6 descriptors + 2048-dim Morgan count vectors)
    print("Computing RDKit descriptors and Morgan count fingerprints (radius=2, 2048)...")
    X_train_desc, X_train_morgan = featurize_smiles(train_df["Drug"].tolist())
    X_valid_desc, X_valid_morgan = featurize_smiles(valid_df["Drug"].tolist())
    X_test_desc, X_test_morgan = featurize_smiles(test_df["Drug"].tolist())

    # TPSA is column 0 of X_*_desc; keep 2D shape (N, 1) for scikit-learn
    X_train_tpsa = X_train_desc[:, [0]]
    X_valid_tpsa = X_valid_desc[:, [0]]
    X_test_tpsa = X_test_desc[:, [0]]

    print(f"  Train descriptors : {X_train_desc.shape}")
    print(f"  Train Morgan FP   : {X_train_morgan.shape}")
    print(f"  Example max count in a single Morgan bit: {int(X_train_morgan.max())}\n")

    # 3. Define our 3 baselines (all use class_weight='balanced')
    #    Note: Pipeline fits StandardScaler ONLY on training data -> zero leakage.
    models = {
        "LogReg (TPSA only)": (
            Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(class_weight="balanced", random_state=RANDOM_SEED)),
            ]),
            X_train_tpsa,
            X_valid_tpsa,
            X_test_tpsa,
        ),
        "RF (6 descriptors)": (
            RandomForestClassifier(
                n_estimators=500,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            X_train_desc,
            X_valid_desc,
            X_test_desc,
        ),
        "RF (Morgan counts)": (
            RandomForestClassifier(
                n_estimators=500,
                class_weight="balanced",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
            X_train_morgan,
            X_valid_morgan,
            X_test_morgan,
        ),
    }

    valid_results = {}
    test_results = {}
    preds_df = pd.DataFrame({
        "Drug_ID": test_df["Drug_ID"],
        "Drug": test_df["Drug"],
        "Y": y_test,
    })

    # 4. Fit on TRAIN only, then score on VALID and TEST
    for name, (model, X_tr, X_va, X_te) in models.items():
        model.fit(X_tr, y_train)

        # predict_proba returns [prob_class_0, prob_class_1]; column [:, 1] is P(BBB+)
        valid_prob = model.predict_proba(X_va)[:, 1]
        test_prob = model.predict_proba(X_te)[:, 1]

        valid_results[name] = compute_metrics(y_valid, valid_prob)
        test_results[name] = compute_metrics(y_test, test_prob)

        # Store probability column for Day 11 ROC/PR plotting
        col_key = (
            name.lower()
            .replace(" ", "_")
            .replace("(", "")
            .replace(")", "")
        )
        preds_df[f"prob_{col_key}"] = test_prob

    # 5. Print side-by-side tables
    print("=== VALIDATION SET BASELINES (Scaffold Split) ===")
    print(format_metrics_table(valid_results))

    print("\n=== TEST SET BASELINES (Scaffold Split — Benchmark to Beat) ===")
    print(format_metrics_table(test_results))

    # 6. Save results to disk
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "split": "scaffold",
        "seed": RANDOM_SEED,
        "morgan_config": {"radius": 2, "fpSize": 2048, "type": "counts"},
        "valid": valid_results,
        "test": test_results,
    }
    metrics_path = results_dir / "baseline_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    preds_path = results_dir / "baseline_test_preds.csv"
    preds_df.to_csv(preds_path, index=False)

    print(f"\nSaved metrics     -> {metrics_path}")
    print(f"Saved predictions -> {preds_path}")


if __name__ == "__main__":
    main()