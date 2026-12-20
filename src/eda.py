"""
Exploratory Data Analysis (EDA) for Iris dataset.

Yeh script:
- dataset ka summary print karti hai
- basic visualizations banati hai aur outputs/figures me save karti hai

Plots:
1. Species count plot
2. Histograms for features
3. Box plots by species
4. Pairplot
5. Correlation heatmap
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # Non-GUI backend, Windows/terminal me safe.

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import FIGURES_DIR, FEATURE_COLUMNS, TARGET_COLUMN
from src.data_loader import get_dataset_info, load_iris_csv


def run_eda(df: pd.DataFrame) -> dict:
    """Run EDA and save figures. Returns summary info."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    info = get_dataset_info(df)

    # 1. Species distribution
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(data=df, x=TARGET_COLUMN, hue=TARGET_COLUMN, palette="Set2", legend=False)
    ax.set_title("Iris Species Count")
    ax.set_xlabel("Species")
    ax.set_ylabel("Count")
    for container in ax.containers:
        ax.bar_label(container)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "species_count.png", dpi=150)
    plt.close()

    # 2. Histograms
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, col in zip(axes.flat, FEATURE_COLUMNS):
        sns.histplot(data=df, x=col, kde=True, ax=ax, color="teal")
        ax.set_title(f"Distribution of {col}")
    fig.suptitle("Feature Distributions", fontsize=14)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_histograms.png", dpi=150)
    plt.close()

    # 3. Box plots by species
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, col in zip(axes.flat, FEATURE_COLUMNS):
        sns.boxplot(data=df, x=TARGET_COLUMN, y=col, hue=TARGET_COLUMN, ax=ax, palette="Set2", legend=False)
        ax.set_title(f"{col} by species")
        ax.tick_params(axis="x", rotation=15)
    fig.suptitle("Feature Box Plots by Species", fontsize=14)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "boxplots_by_species.png", dpi=150)
    plt.close()

    # 4. Pairplot
    pair = sns.pairplot(df[FEATURE_COLUMNS + [TARGET_COLUMN]], hue=TARGET_COLUMN, diag_kind="hist", palette="Set2")
    pair.fig.suptitle("Pairplot of Iris Features", y=1.02)
    pair.savefig(FIGURES_DIR / "pairplot.png", dpi=150)
    plt.close("all")

    # 5. Correlation heatmap (numeric features only)
    plt.figure(figsize=(7, 5))
    corr = df[FEATURE_COLUMNS].corr()
    sns.heatmap(corr, annot=True, cmap="Blues", fmt=".2f", square=True)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    # Console summary (beginner-friendly)
    print("\n=== EDA SUMMARY ===")
    print("Rows:", info["rows"])
    print("Columns:", info["columns"])
    print("Missing values per column:", info["missing_values"])
    print("Duplicate rows:", info["duplicates"])
    print("Species counts:", info["species_counts"])
    print("\nStatistical summary:")
    print(df[FEATURE_COLUMNS].describe().round(3).to_string())
    print(f"\nFigures saved in: {FIGURES_DIR}")

    return info


if __name__ == "__main__":
    data = load_iris_csv()
    run_eda(data)
