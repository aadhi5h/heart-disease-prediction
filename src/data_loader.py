"""
Data loading utilities for the Heart Disease Prediction project.

Merges all 4 UCI Heart Disease databases: Cleveland, Hungarian, Switzerland, VA.
Source: https://archive.ics.uci.edu/dataset/45/heart+disease
Each file: comma-separated, no header, 14 columns, missing values as "?".
"""

import os
import pandas as pd
import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(_THIS_DIR, "..", "data")

COLUMN_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

SOURCE_FILES = {
    "cleveland": "processed.cleveland.data",
    "hungarian": "processed.hungarian.data",
    "switzerland": "processed.switzerland.data",
    "va": "processed.va.data",
}


def load_raw_data() -> pd.DataFrame:
    """Load and merge all 4 UCI databases into one DataFrame."""
    frames = []
    for source_name, filename in SOURCE_FILES.items():
        path = os.path.join(DATA_DIR, filename)
        df = pd.read_csv(path, header=None, names=COLUMN_NAMES, na_values="?")
        df["source"] = source_name
        frames.append(df)

    merged = pd.concat(frames, ignore_index=True)

    # Physiologically impossible zeros are recording placeholders for "not measured"
    # (all 123 Switzerland rows + 49 VA rows have chol=0; 1 stray trestbps=0 in VA).
    ZERO_AS_MISSING = ["chol", "trestbps"]
    for col in ZERO_AS_MISSING:
        merged[col] = merged[col].replace(0, np.nan)

    merged["target"] = (merged["num"] > 0).astype(int)
    merged = merged.drop(columns=["num"])
    return merged


if __name__ == "__main__":
    df = load_raw_data()
    print(df.shape)
    print(df["source"].value_counts())
    print("\nMissing values per column:\n", df.isnull().sum())
    print("\nTarget distribution:\n", df["target"].value_counts())