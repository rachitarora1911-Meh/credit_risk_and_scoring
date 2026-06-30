"""
data.py
=======
Load and prepare the German Credit dataset (a real, well-known credit-risk
dataset: 1,000 real loan applicants, 20 attributes, labelled good/bad credit).

Source: UCI "Statlog (German Credit Data)", pulled via OpenML and cached locally
so the project runs offline after the first download.

Keeps things simple and leakage-safe:
  * target: bad credit -> 1 (default), good -> 0 (repaid)
  * 80/20 train/test split, stratified, seed 42
  * categorical columns one-hot encoded; the test set is aligned to the train
    columns so encoding is fit on train only.
"""

from __future__ import annotations

import os

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CACHE = os.path.join(DATA_DIR, "german_credit.csv")
os.makedirs(DATA_DIR, exist_ok=True)

TARGET = "default"


def load_raw() -> pd.DataFrame:
    """Return the raw dataframe (cached locally after first fetch)."""
    if os.path.exists(CACHE):
        return pd.read_csv(CACHE)

    from sklearn.datasets import fetch_openml

    ds = fetch_openml("credit-g", version=1, as_frame=True)
    df = ds.frame.copy()
    # 'class' column holds good/bad -> map to a 0/1 default flag.
    df[TARGET] = (df["class"] == "bad").astype(int)
    df = df.drop(columns=["class"])
    df.to_csv(CACHE, index=False)
    return df


def get_splits():
    """Return X_train, X_test, y_train, y_test, and the raw test frame.

    The raw test frame is handy later for portfolio analysis (it still has the
    original `credit_amount` and `duration` in rupee-like units).
    """
    df = load_raw()
    y = df[TARGET]
    X = df.drop(columns=[TARGET])

    cat_cols = X.select_dtypes(exclude="number").columns.tolist()

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED
    )

    # One-hot encode; align test to train columns so nothing is fit on test.
    X_train = pd.get_dummies(X_train_raw, columns=cat_cols)
    X_test = pd.get_dummies(X_test_raw, columns=cat_cols)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    # XGBoost rejects feature names containing '<', '[' or ']' (German Credit
    # has categories like '<0'). Clean them to safe, still-readable names.
    def clean(c):
        return (str(c).replace("<", "lt").replace(">", "gt")
                .replace("[", "(").replace("]", ")"))

    X_train.columns = [clean(c) for c in X_train.columns]
    X_test.columns = [clean(c) for c in X_test.columns]

    return X_train, X_test, y_train, y_test, X_test_raw


if __name__ == "__main__":
    df = load_raw()
    print(f"Loaded German Credit: {df.shape[0]} applicants, {df.shape[1]-1} features")
    print(f"Default rate (bad credit): {df[TARGET].mean():.1%}")
    Xtr, Xte, ytr, yte, _ = get_splits()
    print(f"Train {Xtr.shape}, Test {Xte.shape} after one-hot encoding")
    print("OK")
