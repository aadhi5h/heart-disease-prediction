"""
Preprocessing pipeline for the merged Heart Disease dataset.

Steps:
  1. Drop columns that are too sparse to impute meaningfully (ca, thal — from
     merging Switzerland/VA, which barely recorded these).
  2. Handle missing values (median impute numeric, mode impute categorical).
  3. One-hot encode categorical variables.
  4. Standardize numeric features.
  5. Stratified 80/20 train/test split.
"""

from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET = "target"
DROP_COLS = ["ca", "thal", "source"]  # too sparse after merging 4 sources
CATEGORICAL_COLS = ["cp", "restecg", "slope", "sex", "fbs", "exang"]
NUMERIC_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in NUMERIC_COLS:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    for col in CATEGORICAL_COLS:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])
    return df


def encode_and_split(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, StandardScaler, list]:
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df = handle_missing(df)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X = pd.get_dummies(X, columns=CATEGORICAL_COLS, drop_first=True)
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=feature_names, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=feature_names, index=X_test.index
    )

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_names


if __name__ == "__main__":
    from data_loader import load_raw_data

    data = load_raw_data()
    X_train, X_test, y_train, y_test, scaler, features = encode_and_split(data)
    print("Train shape:", X_train.shape)
    print("Test shape:", X_test.shape)
    print("Features after encoding:", features)