"""
Model training for Iris classification.

Yeh script:
- multiple algorithms compare karti hai
- cross-validation se stable estimate leti hai
- GridSearchCV se best model tune karti hai
- best model aur metrics save karti hai
"""

from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    COMPARISON_FILE,
    METRICS_DIR,
    METRICS_FILE,
    MODEL_FILE,
    MODELS_DIR,
    RANDOM_STATE,
)


def get_model_candidates() -> dict:
    """Return model candidates and parameter grids."""
    # Pipelines use scaler where helpful. Trees/forests don't need scaling,
    # but using a pipeline keeps interface consistent.
    candidates = {
        "Logistic Regression": {
            "pipeline": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
            "params": {
                "model__solver": ["lbfgs"],
                # Using defaults for stable cross-version behavior.
            },
        },
        "KNN": {
            "pipeline": Pipeline(
                [("scaler", StandardScaler()), ("model", KNeighborsClassifier())]
            ),
            "params": {
                "model__n_neighbors": [3, 5, 7],
                "model__weights": ["uniform", "distance"],
            },
        },
        "Decision Tree": {
            "pipeline": Pipeline([("model", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
            "params": {
                "model__max_depth": [2, 3, 4, None],
                "model__min_samples_split": [2, 4],
            },
        },
        "SVM": {
            "pipeline": Pipeline(
                [("scaler", StandardScaler()), ("model", SVC(random_state=RANDOM_STATE))]
            ),
            "params": {
                "model__C": [0.1, 1, 10],
                "model__kernel": ["linear", "rbf"],
                "model__gamma": ["scale"],
            },
        },
        "Random Forest": {
            "pipeline": Pipeline(
                [("model", RandomForestClassifier(random_state=RANDOM_STATE))]
            ),
            "params": {
                "model__n_estimators": [50, 100],
                "model__max_depth": [2, 3, None],
            },
        },
    }
    return candidates


def train_and_select_best(X_train, y_train):
    """Compare models using CV and tune the best one with GridSearchCV."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = get_model_candidates()
    rows = []
    tuned_models = {}

    print("\n=== MODEL COMPARISON (5-fold CV on training data) ===")
    for name, spec in candidates.items():
        # Cross-validation on default/tuned candidate? We'll do a small GridSearch for each
        # and use best CV score. This keeps comparison fair.
        grid = GridSearchCV(
            estimator=spec["pipeline"],
            param_grid=spec["params"],
            cv=cv,
            scoring="accuracy",
            n_jobs=None,  # keep default for Windows stability
        )
        grid.fit(X_train, y_train)
        best_estimator = grid.best_estimator_
        best_cv_score = float(grid.best_score_)

        # Additional CV f1-macro for reporting
        cv_f1 = cross_val_score(best_estimator, X_train, y_train, cv=cv, scoring="f1_macro")

        tuned_models[name] = {
            "estimator": best_estimator,
            "best_params": grid.best_params_,
            "cv_accuracy_mean": best_cv_score,
            "cv_accuracy_std": float(grid.cv_results_["std_test_score"][grid.best_index_]),
            "cv_f1_macro_mean": float(cv_f1.mean()),
            "cv_f1_macro_std": float(cv_f1.std()),
        }

        rows.append(
            {
                "model": name,
                "cv_accuracy_mean": round(best_cv_score, 4),
                "cv_accuracy_std": round(float(grid.cv_results_["std_test_score"][grid.best_index_]), 4),
                "cv_f1_macro_mean": round(float(cv_f1.mean()), 4),
                "cv_f1_macro_std": round(float(cv_f1.std()), 4),
                "best_params": json.dumps(grid.best_params_),
            }
        )
        print(f"{name:20s} | CV Accuracy: {best_cv_score:.4f} | CV F1-macro: {cv_f1.mean():.4f}")

    comparison_df = pd.DataFrame(rows).sort_values(
        by=["cv_accuracy_mean", "cv_f1_macro_mean"], ascending=False
    ).reset_index(drop=True)

    best_name = comparison_df.iloc[0]["model"]
    best_info = tuned_models[best_name]
    print(f"\nBest model selected: {best_name}")

    return best_name, best_info, comparison_df, tuned_models


def evaluate_on_test(model, X_test, y_test) -> dict:
    """Evaluate selected model on held-out test set."""
    preds = model.predict(X_test)
    acc = float(accuracy_score(y_test, preds))
    f1 = float(f1_score(y_test, preds, average="macro"))
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)
    report_text = classification_report(y_test, preds, zero_division=0)
    return {
        "test_accuracy": acc,
        "test_f1_macro": f1,
        "classification_report": report,
        "classification_report_text": report_text,
        "predictions": preds.tolist(),
    }


def save_artifacts(best_name, best_info, test_metrics, comparison_df, X_train, y_train, X_test, y_test) -> None:
    """Save model and metrics files."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_info["estimator"], MODEL_FILE)
    comparison_df.to_csv(COMPARISON_FILE, index=False)

    metrics = {
        "project": "Iris Flower Classification",
        "selected_model": best_name,
        "best_params": best_info["best_params"],
        "cross_validation": {
            "folds": 5,
            "cv_accuracy_mean": best_info["cv_accuracy_mean"],
            "cv_accuracy_std": best_info["cv_accuracy_std"],
            "cv_f1_macro_mean": best_info["cv_f1_macro_mean"],
            "cv_f1_macro_std": best_info["cv_f1_macro_std"],
        },
        "test_metrics": {
            "test_accuracy": test_metrics["test_accuracy"],
            "test_f1_macro": test_metrics["test_f1_macro"],
            "classification_report": test_metrics["classification_report"],
        },
        "data_split": {
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "random_state": RANDOM_STATE,
        },
    }

    with open(METRICS_FILE, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nSaved model: {MODEL_FILE}")
    print(f"Saved metrics: {METRICS_FILE}")
    print(f"Saved comparison: {COMPARISON_FILE}")


def train(X_train, X_test, y_train, y_test) -> dict:
    """Main training function."""
    best_name, best_info, comparison_df, _ = train_and_select_best(X_train, y_train)
    test_metrics = evaluate_on_test(best_info["estimator"], X_test, y_test)

    print("\n=== TEST SET EVALUATION ===")
    print(f"Accuracy: {test_metrics['test_accuracy']:.4f}")
    print(f"F1-macro: {test_metrics['test_f1_macro']:.4f}")
    print("\nClassification report:")
    print(test_metrics["classification_report_text"])

    save_artifacts(best_name, best_info, test_metrics, comparison_df, X_train, y_train, X_test, y_test)

    return {
        "best_model_name": best_name,
        "best_model": best_info["estimator"],
        "comparison": comparison_df,
        "test_metrics": test_metrics,
    }
