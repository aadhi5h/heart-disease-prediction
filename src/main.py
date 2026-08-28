"""
End-to-end pipeline runner.

Usage:
    python main.py

Runs: load data -> EDA -> preprocess -> train -> evaluate.
"""

import os
import joblib

from data_loader import load_raw_data
from eda import run_eda
from preprocess import encode_and_split
from train import train_model, MODEL_PATH
from evaluate import evaluate


def main():
    print("Step 1/4: Loading + merging data...")
    df = load_raw_data()
    print(f"  Loaded {df.shape[0]} rows from {df['source'].nunique()} sources.\n")

    print("Step 2/4: Running EDA...")
    run_eda(df)
    print()

    print("Step 3/4: Preprocessing + training...")
    X_train, X_test, y_train, y_test, scaler, features = encode_and_split(df)
    model = train_model(X_train, y_train)
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump({"model": model, "scaler": scaler, "features": features}, MODEL_PATH)
    print(f"  Model saved to {MODEL_PATH}\n")

    print("Step 4/4: Evaluating on test set...")
    evaluate(model, X_test, y_test, features)


if __name__ == "__main__":
    main()