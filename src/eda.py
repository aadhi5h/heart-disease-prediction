"""
Exploratory Data Analysis for the merged Heart Disease dataset.

Generates and saves:
  outputs/01_class_distribution.png
  outputs/02_correlation_heatmap.png
  outputs/03_feature_boxplots.png
  outputs/04_numeric_histograms.png
And prints missing values / class balance / outlier summaries.
"""

import os
import matplotlib.pyplot as plt
import seaborn as sns

from data_loader import load_raw_data

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(_THIS_DIR, "..", "outputs")
NUMERIC_COLS = ["age", "trestbps", "chol", "thalach", "oldpeak"]


def run_eda(df, out_dir: str = OUT_DIR) -> None:
    os.makedirs(out_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    print("=== Missing values per column ===")
    print(df.isnull().sum())
    print()

    print("=== Target class distribution ===")
    counts = df["target"].value_counts()
    print(counts)
    print(f"Class balance: {counts[1] / len(df):.1%} positive\n")

    plt.figure(figsize=(5, 4))
    sns.countplot(x="target", data=df, hue="target", legend=False, palette="viridis")
    plt.title("Target Class Distribution (0 = No Disease, 1 = Disease)")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/01_class_distribution.png", dpi=150)
    plt.close()

    plt.figure(figsize=(10, 8))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/02_correlation_heatmap.png", dpi=150)
    plt.close()

    print("=== Features most correlated with target ===")
    print(corr["target"].sort_values(ascending=False))
    print()

    fig, axes = plt.subplots(1, len(NUMERIC_COLS), figsize=(4 * len(NUMERIC_COLS), 4))
    for ax, col in zip(axes, NUMERIC_COLS):
        sns.boxplot(y=df[col], ax=ax, color="skyblue")
        ax.set_title(col)
    plt.suptitle("Outlier Check — Numeric Features")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/03_feature_boxplots.png", dpi=150)
    plt.close()

    print("=== Outlier counts (IQR method) ===")
    for col in NUMERIC_COLS:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = df[(df[col] < lower) | (df[col] > upper)].shape[0]
        print(f"{col}: {n_out} outliers (bounds {lower:.1f} - {upper:.1f})")
    print()

    df[NUMERIC_COLS].hist(figsize=(12, 8), bins=20, color="teal", edgecolor="black")
    plt.suptitle("Distribution of Numeric Features")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/04_numeric_histograms.png", dpi=150)
    plt.close()

    print(f"EDA plots saved to '{out_dir}/'")


if __name__ == "__main__":
    data = load_raw_data()
    run_eda(data)