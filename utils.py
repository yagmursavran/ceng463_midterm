"""Shared helpers for the CENG 463 take-home (Q1, Q2, Q4, Q5 reuse these).

Dataset: UCI Bank Marketing (bank-full.csv, ';' separated).
"""
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEED = 42
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SPLIT_DIR = DATA_DIR / "splits"
FIG_DIR = ROOT / "results" / "figures"
TAB_DIR = ROOT / "results" / "tables"
for _d in (DATA_DIR, SPLIT_DIR, FIG_DIR, TAB_DIR):
    _d.mkdir(parents=True, exist_ok=True)

TARGET = "y"
RAW_NUM_COLS = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
CAT_COLS = ["job", "marital", "education", "default", "housing", "loan",
            "contact", "month", "poutcome"]
# 'duration' is only known AFTER the call -> excluded from the feature set (decision, see notebook).
DROPPED_COLS = ["duration"]
NUM_COLS = ["age", "balance", "day", "campaign", "pdays", "previous", "prev_contacted"]
FEATURES = NUM_COLS + CAT_COLS


def load_raw(path):
    return pd.read_csv(path, sep=";", skipinitialspace=True)


def clean(df):
    """Row-wise, label-free recoding rules (no statistics are learned here)."""
    df = df.copy()
    # hidden missing values: 'unknown' -> NaN
    df[CAT_COLS] = df[CAT_COLS].replace("unknown", np.nan)
    # pdays == -1 is a sentinel meaning 'never contacted before'
    df["prev_contacted"] = (df["pdays"] != -1).astype(int)
    df["pdays"] = df["pdays"].replace(-1, np.nan)
    df[TARGET] = (df[TARGET] == "yes").astype(int)
    return df


def make_preprocessor(num_cols=None, cat_cols=None, scale=True):
    """Leakage-safe preprocessing. Everything is learned from the data passed to .fit()
    (i.e. the training fold only, when used inside a Pipeline / cross-validation)."""
    num_cols = NUM_COLS if num_cols is None else num_cols
    cat_cols = CAT_COLS if cat_cols is None else cat_cols
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    cat_steps = [
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
    return ColumnTransformer(
        [("num", Pipeline(num_steps), list(num_cols)),
         ("cat", Pipeline(cat_steps), list(cat_cols))],
        sparse_threshold=0.0,  # dense output (small data)
    )


def load_splits():
    """Returns dict with X_/y_ for train, val, test (all original columns kept)."""
    df = pd.read_csv(DATA_DIR / "clean.csv")
    idx = np.load(SPLIT_DIR / "split_indices.npz")
    out = {}
    for name in ("train", "val", "test"):
        part = df.iloc[idx[name]]
        out[f"X_{name}"] = part.drop(columns=[TARGET])
        out[f"y_{name}"] = part[TARGET]
    return out


def env_summary():
    import sklearn, matplotlib, os
    lines = [
        f"Python      : {sys.version.split()[0]}",
        f"Platform    : {platform.platform()}",
        f"Processor   : {platform.processor() or 'n/a'}",
        f"CPU cores   : {os.cpu_count()}",
        f"numpy       : {np.__version__}",
        f"pandas      : {pd.__version__}",
        f"scikit-learn: {sklearn.__version__}",
        f"matplotlib  : {matplotlib.__version__}",
        f"Random seed : {SEED}",
    ]
    return "\n".join(lines)


def save_table(df, name, index=False):
    df.to_csv(TAB_DIR / f"{name}.csv", index=index)
    try:
        (TAB_DIR / f"{name}.tex").write_text(df.to_latex(index=index, float_format="%.4f"))
    except Exception as e:  # to_latex needs jinja2 in newer pandas
        print("LaTeX export skipped:", e)
