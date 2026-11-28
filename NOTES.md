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