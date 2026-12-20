"""
Evaluation script for saved Iris model.

Yeh script:
- saved model load karti hai
- test data par predictions karti hai
- confusion matrix aur model comparison chart save karti hai
"""

from __future__ import annotations

import json

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report

from src.config import (
    COMPARISON_FILE,
    FIGURES_DIR,
    METRICS_FILE,
    MODEL_FILE,
)


def load_saved_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_FILE}. Pehle training run karo: python -m src.train_model"
        )
    return joblib.load(MODEL_FILE)


def evaluate_saved_model(X_test, y_test) -> dict:
    """Evaluate saved model and save evaluation figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    model = load_saved_model()
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    report_text = classification_report(y_test, preds, zero_division=0)
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)

    print("\n=== SAVED MODEL EVALUATION ===")
    print(f"Accuracy: {acc:.4f}")
    print(report_text)

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(y_test, preds, ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix - Iris Classifier")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    # Model comparison chart (if available)
    if COMPARISON_FILE.exists():
        comp = pd.read_csv(COMPARISON_FILE)
        plt.figure(figsize=(8, 4.5))
        sns.barplot(data=comp, x="cv_accuracy_mean", y="model", hue="model", palette="viridis", legend=False)
        plt.xlim(0, 1.0)
        plt.xlabel("Mean CV Accuracy (5-fold)")
        plt.ylabel("Model")
        plt.title("Model Comparison")
        for i, row in comp.iterrows():
            plt.text(row["cv_accuracy_mean"] + 0.005, i, f"{row['cv_accuracy_mean']:.3f}", va="center")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
        plt.close()

    # Save evaluation summary (separate from training metrics)
    eval_summary = {
        "accuracy": float(acc),
        "classification_report": report,
    }
    eval_file = METRICS_FILE.parent / "evaluation_summary.json"
    with open(eval_file, "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)

    print(f"Evaluation figures saved in: {FIGURES_DIR}")
    return eval_summary


if __name__ == "__main__":
    # Standalone run: load data, preprocess, evaluate saved model.
    from src.data_loader import load_iris_csv
    from src.preprocess import preprocess

    df = load_iris_csv()
    _, X_test, _, y_test = preprocess(df)
    evaluate_saved_model(X_test, y_test)
