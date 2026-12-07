# Lab Notebook — BBB-GNN

## Day 1: Environment, Repo & First Look
- Python 3.11 virtual environment (`.venv`) created on Windows.
- Note: `PyTDC` 1.1.15 tries to build `tiledbsoma` (fails on Windows without `tiledbsoma.dll`). Installed with `pip install PyTDC --no-deps` plus core helper packages (`requests`, `tqdm`, `fuzzywuzzy`, `huggingface_hub`, `pyyaml`), CPU PyTorch, RDKit, and scientific Python stack.
- Dataset splits observed (`ADME(name='BBB_Martins').get_split()`, default split):
- Total: 2,030 molecules
  - Train: 1,421 (70.0%)
  - Valid: 203 (10.0%)
  - Test: 406 (20.0%)
  - First look: heavily skewed toward BBB+ (`Y = 1`); SMILES include formal charges (`[N+]([O-])`), chirality (`@`/`@@`), and multi-ring structures.
  
## Day 2: Exploratory Data Analysis
- Verified all 2,030 SMILES strings parse cleanly in RDKit (0 invalid). The dataset is heavily imbalanced at 76.4% BBB+ (1,551) vs 23.6% BBB- (479), confirming that plain accuracy would be misleading.
- All six physicochemical descriptors separate the classes in the direction predicted by passive lipid diffusion: BBB+ molecules have far lower median TPSA (47.0 vs 109.6 Å²), lower MW (308 vs 407 Da), higher logP (2.79 vs 1.29), and fewer H-bond donors (mean 1.05 vs 3.16).
- Using the 90 Å² CNS threshold alone separates the data into 87.9% BBB+ (TPSA ≤ 90 Å², n = 1,502) vs 43.8% BBB+ (TPSA > 90 Å², n = 528), explaining why a single-feature TPSA logistic regression will already be a meaningful baseline.
- Saved overview figure to `results/figures/01_dataset_overview.png`.

## Day 3: Splits & Data Leakage Audit
- Compared TDC `random` vs `scaffold` splits (`seed=42`) using 2D Bemis-Murcko scaffolds (`includeChirality=False`).
- Note: TDC's default `get_split()` matched the random split.

| Split | Shared Unique Ring Scaffolds (Train ∩ Test) | Test Molecules Sharing a Train Scaffold | Test BBB+ Rate |
| :--- | :--- | :--- | :--- |
| Random | 113 / 277 (40.8%) | 215 / 406 (53.0%) | 74.6% |
| Scaffold | 0 / 195 (0.0%) | 0 / 406 (0.0%) | 80.8% |

- Extra observation: In the scaffold split, all 99 acyclic (ring-free) molecules with empty scaffold `""` are grouped together in the test set, and class balance shifts slightly across splits (74.3% train / 82.3% valid / 80.8% test).
- **Decision:** `data/splits/scaffold_*.csv` is locked as the **primary evaluation split** for all models (Days 4–12); `data/splits/random_*.csv` is cached for secondary comparison on Day 10.

## Day 4: Metrics & Classical Baselines (Scaffold Split)
- Built reusable `src/metrics.py` (AUROC, AUPRC, Accuracy, Balanced Accuracy, MCC, F1).
- Trained 3 class-weighted (`class_weight='balanced'`) scikit-learn baselines on `scaffold_train.csv` and evaluated on `scaffold_valid.csv` and `scaffold_test.csv`.

### Test Set Baselines (Scaffold Split, n = 406)
| Model | AUROC | AUPRC | BalAcc | MCC | F1 | Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LogReg (TPSA only) | 0.8400 | 0.9513 | 0.7650 | 0.4815 | 0.8829 | 0.8177 |
| RF (6 descriptors) | 0.8617 | 0.9560 | 0.7931 | 0.5475 | 0.9031 | 0.8473 |
| RF (Morgan counts, r=2, 2048) | 0.8955 | 0.9651 | 0.7931 | 0.6184 | 0.9309 | 0.8867 |

- Takeaways: TPSA alone reaches 0.8400 AUROC; adding local 2D substructure counts via Morgan fingerprints lifts AUROC to 0.8955 and MCC to 0.6184, setting a strong benchmark for the GNN.
- Saved metrics to `results/baseline_metrics.json` and test probabilities to `results/baseline_test_preds.csv`.

## Day 5: Molecular Graph Representation
- Built reusable `src/graph_featurizer.py` converting SMILES strings into PyTorch graph dictionaries (`x`, `edge_index`, `edge_attr`).
- Feature dimensions: **37** binary atom features (element, degree, formal charge, hybridization, total Hs, aromatic, in-ring; each with an "Other" bucket) and **7** binary bond features (bond type, conjugated, in-ring). Every undirected bond is stored as 2 directed edges (`u -> v` and `v -> u`).
- Unit tests passed (`src/day05_check_graphs.py`):
  - Aspirin: 13 heavy atoms, 13 bonds -> 26 directed edges (`x: [13, 37]`, `edge_index: [2, 26]`, `edge_attr: [26, 7]`).
  - Single-atom ion `[Na+]`: safely produces empty `[2, 0]` / `[0, 7]` edge tensors without crashing.
  - All 2,030 molecules across `scaffold_train/valid/test` converted with 0 failures and 0 NaNs (molecule sizes span 2 to 132 heavy atoms).
- Observed RDKit warning (`not removing hydrogen atom without neighbors`) on a few salt SMILES containing isolated `[H+]` fragments; handled cleanly by the "Other" element slot.
- Saved atom-indexed aspirin structure to `results/figures/day05_aspirin_indices.png`.

## Day 6: Graph Batching & DataLoader
- Built reusable `src/dataset.py` with `MoleculeGraphDataset` and `collate_graphs` (merges variable-size molecules into one disconnected super-graph by concatenating `x`/`edge_attr`, shifting `edge_index` by running atom offsets, and creating the `batch` ownership vector).
- All Day 6 verification tests passed (`src/day06_check_batching.py`): 3-molecule batch assertions, mixed zero-edge `[Na+]` ion batching, and full shuffled epoch iteration (1,421 graphs -> 23 batches of size 64).

## Day 7: From-Scratch GNN Architecture & Unit Tests
- Built `src/model.py` in pure PyTorch (no PyTorch Geometric):
  - Pure-PyTorch scatter ops (`scatter_sum`, `scatter_mean`, `scatter_max` via `index_add` and `scatter_reduce`).
  - `MessagePassingLayer`: `ReLU(h[src] + bond_emb)` -> `scatter_sum` -> 2-layer MLP update + residual connection + `LayerNorm`.
  - `BBBGNN`: atom encoder (`37 -> 128`), 4 message-passing layers (4-hop receptive field), concatenated `mean + max + sum` readout (`384`-dim), and 2-layer MLP logit head (**257,281 trainable parameters**).
- All unit tests passed (`src/day07_check_model.py`):
  - Scatter helpers hand-check (including negative-value `scatter_max`): PASSED.
  - Output shape test: batch of 8 -> `(8,)`, single zero-edge `[Na+]` ion -> `(1,)`, 0 NaNs.
  - Permutation invariance on aspirin (scrambled atoms & edges): original `1.485561` vs permuted `1.485561` (`diff = 0.00e+00 < 1e-5`).
  - Overfit test (32 balanced molecules, 200 steps): loss dropped `1.04065 -> 0.00004`, accuracy `50.0% -> 100.0%`.

  ## Day 8: Single-Seed GNN Training Loop (Seed 0)
- Built reusable `src/train_utils.py` (class-weighted `BCEWithLogitsLoss` with `pos_weight = N_neg / N_pos`, `AdamW` lr=1e-3, weight_decay=1e-4, gradient clipping max_norm=5.0, batch size 64, early stopping on validation AUROC with patience=25) and `src/day08_train_single.py`.
- Training dynamics (Seed 0, CPU time: 291.0s):
  - Best validation AUROC: **0.8387** at epoch 42 (early stopping triggered at epoch 67 as train loss kept dropping to 0.0795 while val AUROC plateaued around 0.81–0.83).
  - Saved learning curves to `results/figures/02_learning_curves.png` and metrics to `results/day08_single_seed.json`.
- Held-out scaffold test score (Seed 0):
  - **AUROC: 0.8760** | AUPRC: 0.9557 | BalAcc: 0.7880 | MCC: 0.4782 | F1: 0.8471 | Acc: 0.7759.
  - Already outperforms LogReg (TPSA: 0.8400) and RF (6 descriptors: 0.8617) on AUROC purely from molecular graphs, trailing RF (Morgan counts: 0.8955) by ~0.020 on a single seed.
  - Note: lower MCC at the 0.50 cutoff reflects conservative probability calibration from `pos_weight < 1` on an 80.8% BBB+ test split (strong Balanced Accuracy of 0.7880 confirms balanced class recall).

## Day 9: 5-Seed GNN Training & Probability Ensemble (Scaffold Split)
- Trained 5 independent seeds (`0–4`) using `src/day09_train_ensemble.py` (4 layers, hidden=128, dropout=0.2, lr=1e-3, AdamW, patience=25; total CPU runtime: 32.0 min).
- Saved `results/config.json`, `results/gnn_metrics.json`, `results/gnn_histories.json`, `results/gnn_valid_preds.csv`, `results/gnn_test_preds.csv`, and git-ignored checkpoints `results/checkpoints/gnn_seed0..4.pt`.

### Per-Seed Variance (Scaffold Split)
- Validation AUROC across 5 seeds: **0.8465 ± 0.0100** (ensemble: **0.8629**)
- Test AUROC ranged from **0.8191** (seed 1, best epoch 96) to **0.8680** (seed 0, best epoch 42), confirming notable run-to-run variance on 1,421 training graphs.

### Honest Test Comparison: GNN vs Classical Baselines (Scaffold Split, n = 406)
| Model | AUROC | AUPRC | BalAcc | MCC | F1 | Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LogReg (TPSA only) | 0.8400 | 0.9513 | 0.7650 | 0.4815 | 0.8829 | 0.8177 |
| RF (6 descriptors) | 0.8617 | 0.9560 | 0.7931 | 0.5475 | 0.9031 | 0.8473 |
| RF (Morgan counts, r=2, 2048) | 0.8955 | 0.9651 | 0.7931 | 0.6184 | 0.9309 | 0.8867 |
| GNN (5-seed mean ± std) | 0.8435 ± 0.0182 | 0.9469 ± 0.0086 | 0.7696 ± 0.0094 | 0.4807 ± 0.0148 | 0.8772 ± 0.0084 | 0.8108 ± 0.0108 |
| **GNN (5-seed ensemble)** | **0.8573** | **0.9530** | **0.7824** | **0.5148** | **0.8910** | **0.8300** |

- Takeaways:
  - Ensembling all 5 seeds improved every metric over the 5-seed mean (+0.0138 test AUROC, +0.0341 test MCC) and lifted validation AUROC above every single individual seed (0.8629).
  - The pure-graph GNN ensemble beats TPSA Logistic Regression and approaches the 6-descriptor RF, while trailing Morgan-count RF (~0.038 AUROC gap)—consistent with published small-data cheminformatics benchmarks.
  - Next (Day 10): test adding the 6 global descriptors at readout (ablation) and tuning model capacity/dropout strictly on validation AUROC.
