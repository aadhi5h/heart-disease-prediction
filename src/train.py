"""
Train a Logistic Regression model on the merged Heart Disease dataset,
tuning the regularization strength C via 5-fold cross-validated grid search.

Saves the fitted model to models/logistic_regression.joblib
"""

import os
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

from data_loader import load_raw_data
from preprocess import encode_and_split

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(_THIS_DIR, "..", "models", "logistic_regression.joblib")

PARAM_GRID = {
    "C": [0.001, 0.01, 0.1, 1, 10, 100],
    "solver": ["liblinear", "lbfgs"],
}


def train_model(X_train, y_train) -> LogisticRegression:
    base_model = LogisticRegression(max_iter=1000, random_state=42)
    grid = GridSearchCV(
        base_model,
        PARAM_GRID,
        cv=5,
        scoring="roc_auc",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    print(f"Best params: {grid.best_params_}")
    print(f"Best CV ROC-AUC: {grid.best_score_:.4f}")
    return grid.best_estimator_


if __name__ == "__main__":
    data = load_raw_data()
    X_train, X_test, y_train, y_test, scaler, features = encode_and_split(data)

    model = train_model(X_train, y_train)
    joblib.dump({"model": model, "scaler": scaler, "features": features}, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")