# CENG 463 Take-Home – Q1

1. `pip install -r requirements.txt`
2. Download UCI "Bank Marketing" (https://archive.ics.uci.edu/dataset/222/bank+marketing), unzip,
   copy `bank-full.csv` to `data/bank-full.csv`.
3. Run `01_data_audit_split.ipynb` top to bottom (about 1 minute).
   Outputs: `data/clean.csv`, `data/splits/split_indices.npz`, `results/figures/*`, `results/tables/*`.
4. Later notebooks (Q2, Q4, Q5) call `utils.load_splits()` and `utils.make_preprocessor()`.

Seed: 42 everywhere. Test split is never touched before the final evaluation (Q5-e).
