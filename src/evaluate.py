"""
Evaluate the trained Logistic Regression model.

Generates and saves:
  outputs/05_confusion_matrix.png
  outputs/06_roc_curve.png
  outputs/07_feature_coefficients.png
Prints Accuracy, Precision, Recall, F1-Score, ROC-AUC and a full
classification report, plus the ranked coefficient interpretation.
"""

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    confusion_matrix,
    classification_report,
)

from data_loader import load_raw_data
from preprocess import encode_and_split
from train import MODEL_PATH

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(_THIS_DIR, "..", "outputs")


def evaluate(model, X_test, y_test, feature_names, out_dir: str = OUT_DIR) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    print("=== Evaluation Metrics ===")
    for k, v in metrics.items():
        print(f"{k.capitalize():10s}: {v:.4f}")
    print()
    print("=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=["No Disease", "Disease"]))

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Disease", "Disease"],
        yticklabels=["No Disease", "Disease"],
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/05_confusion_matrix.png", dpi=150)
    plt.close()

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {metrics['roc_auc']:.3f})", color="darkorange")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/06_roc_curve.png", dpi=150)
    plt.close()

    # Coefficient interpretation
    coefs = pd.Series(model.coef_[0], index=feature_names).sort_values()
    plt.figure(figsize=(8, 6))
    colors = coefs.apply(lambda x: "crimson" if x > 0 else "steelblue")
    coefs.plot(kind="barh", color=colors)
    plt.title("Logistic Regression Coefficients\n(red = increases disease risk, blue = decreases)")
    plt.xlabel("Coefficient value (standardized features)")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/07_feature_coefficients.png", dpi=150)
    plt.close()

    print("=== Top influential features (by |coefficient|) ===")
    print(coefs.reindex(coefs.abs().sort_values(ascending=False).index).round(3))

    print(f"\nEvaluation plots saved to '{out_dir}/'")
    return metrics


if __name__ == "__main__":
    data = load_raw_data()
    X_train, X_test, y_train, y_test, scaler, features = encode_and_split(data)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]

    evaluate(model, X_test, y_test, features)