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