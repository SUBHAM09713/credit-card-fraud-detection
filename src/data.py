"""Credit card transactions made by European cardholders over two days in September 2013
(Worldline and the Machine Learning Group of ULB). 284,807 transactions, 492 frauds.
V1-V28 are anonymised PCA components; Time is seconds since the first transaction.
Downloaded from OpenML (dataset 42175, which keeps the Time column; the better-known copy,
dataset 1597, marks Time as 'ignore', so it is dropped on download)."""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount", "hour"]


def load() -> pd.DataFrame:
    path = DATA / "creditcard.parquet"
    if not path.exists():
        from sklearn.datasets import fetch_openml
        DATA.mkdir(exist_ok=True)
        df = fetch_openml(data_id=42175, as_frame=True, parser="auto").frame
        df.to_parquet(path)
    df = pd.read_parquet(path)
    df["Class"] = pd.to_numeric(df["Class"].astype(str).str.strip("'\"")).astype(int)   # "1", "1.0" or "'1'"
    for c in df.columns:
        if c != "Class":
            df[c] = pd.to_numeric(df[c])
    assert len(df) == 284_807 and df["Class"].sum() == 492 and "Time" in df, "unexpected dataset version"
    return add_features(df)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["hour"] = (df["Time"] // 3600) % 24          # time of day: fraud rates differ at night
    return df


def time_split(df: pd.DataFrame, fractions=(0.6, 0.2, 0.2)):
    """Oldest 60% for training, next 20% for choosing settings, newest 20% for the final test:
    the model is always judged on transactions that happened after the ones it learnt from."""
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    n = len(df)
    a, b = int(fractions[0] * n), int((fractions[0] + fractions[1]) * n)
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def xy(df):
    return df[FEATURES].to_numpy(dtype=float), df["Class"].to_numpy()
