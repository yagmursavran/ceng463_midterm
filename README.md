# CENG 463 Take-Home Midterm

Canan Yağmur Savran (310201020) – CENG 463 Machine Learning, Fall 2026-27.

Repository: https://github.com/yagmursavran/ceng463_midterm

Classification experiments (Questions 1, 2, 4, 5) use the UCI Bank Marketing data (20,000-record stratified
subset, fixed 60/20/20 split, seed 42). Question 3 uses the California Housing regression dataset.

## Contents

| File / folder | Description |
|---|---|
| `01_data_audit_split.ipynb` | Q1: data audit, cleaning, splits, leakage demonstration |
| `02_classification.ipynb` | Q2: Logistic Regression, Naive Bayes, k-NN, dummy baseline, error analysis |
| `03_regression.ipynb` | Q3: California Housing regression, regularization, residual analysis |
| `04_ensembles.ipynb` | Q4: Decision Tree, Random Forest, AdaBoost, Gradient Boosting, feature importance |
| `05_final_selection.ipynb` | Q5: cross-validation comparison, robustness study, paired bootstrap, multi-criteria selection, frozen final test evaluation |
| `utils.py` | Shared constants (seeds, columns), cleaning and preprocessing functions, table/figure helpers |
| `requirements.txt` | Minimum package versions |
| `results/requirements_frozen.txt` | Exact package versions used |
| `results/environment.txt` | Hardware and software summary |
| `results/tables/` | Saved tables (CSV); Q5 files start with `q5_` |
| `results/figures/` | Saved figures (PNG) |
| `report/` | LaTeX source and compiled PDF of the report |

## Reproduce

1. Create the environment and install the packages:

   ```
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

2. Download the UCI "Bank Marketing" data (https://archive.ics.uci.edu/dataset/222/bank+marketing), unzip it and
   copy `bank-full.csv` to `data/bank-full.csv`.

3. Run the notebooks in this order (top to bottom):

   ```
   jupyter nbconvert --to notebook --execute 01_data_audit_split.ipynb --inplace
   jupyter nbconvert --to notebook --execute 02_classification.ipynb --inplace
   jupyter nbconvert --to notebook --execute 03_regression.ipynb --inplace
   jupyter nbconvert --to notebook --execute 04_ensembles.ipynb --inplace
   jupyter nbconvert --to notebook --execute 05_final_selection.ipynb --inplace
   ```

   - Notebook 01 creates `data/clean.csv` and `data/splits/split_indices.npz`, which notebooks 02, 04 and 05 use.
   - Notebook 03 downloads the California Housing data through scikit-learn on its first run
     (internet connection needed) and caches it in `data/sklearn_cache`.
   - Notebook 05 reads the tables saved by notebooks 02 and 04 for a consistency check of the cross-validation scores.
     It takes several minutes to run.

4. Compile the report (two runs of `pdflatex`) from `report/main.tex`.

## Experimental protocol

- Seed 42 everywhere (see Table 4 in the report for every use of a seed).
- The test split is never used before the last cell of notebook 05. That notebook first writes the frozen
  configuration to `results/tables/q5_frozen_config.json` and then evaluates the six frozen candidates once on the
  test set. If it is run again after the test evaluation, it reuses the stored frozen configuration and the stored
  test results instead of evaluating the test set again.
- Timing measurements (training and inference times) were taken on one CPU thread.

## Environment

Python 3.13.3, NumPy 2.5.5, pandas 3.1.2, scikit-learn 1.9.1, Matplotlib 3.11.2, SciPy 1.18.1 on a
MacBook Air 15-inch (2025), Apple M4, 16 GB, macOS 15.2. Exact versions: `results/requirements_frozen.txt`.
