"""
Prediction script for Iris Flower Classification.

Usage examples:
  python -m src.predict --sl 5.1 --sw 3.5 --pl 1.4 --pw 0.2
  python -m src.predict   (interactive mode)
"""

from __future__ import annotations

import argparse

import joblib
import pandas as pd

from src.config import FEATURE_COLUMNS, MODEL_FILE


def load_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_FILE}. Pehle training run karo: python main.py"
        )
    return joblib.load(MODEL_FILE)


def validate_feature(name: str, value: float) -> float:
    """Basic input validation for flower measurements."""
    if value <= 0:
        raise ValueError(f"{name} must be > 0. Got: {value}")
    if value > 15:
        raise ValueError(f"{name} looks too large (> 15 cm). Please check input: {value}")
    return float(value)


def predict_species(sepal_length: float, sepal_width: float, petal_length: float, petal_width: float) -> dict:
    """Predict iris species from measurements."""
    model = load_model()

    values = {
        "sepal_length": validate_feature("sepal_length", sepal_length),
        "sepal_width": validate_feature("sepal_width", sepal_width),
        "petal_length": validate_feature("petal_length", petal_length),
        "petal_width": validate_feature("petal_width", petal_width),
    }

    X = pd.DataFrame([values], columns=FEATURE_COLUMNS)
    prediction = model.predict(X)[0]

    result = {"prediction": str(prediction), "inputs": values}

    # Confidence/probability if available
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        classes = list(model.classes_)
        result["probabilities"] = {str(cls): float(round(prob, 4)) for cls, prob in zip(classes, probs)}
        result["confidence"] = float(round(max(probs), 4))

    return result


def parse_args():
    parser = argparse.ArgumentParser(description="Predict Iris flower species.")
    parser.add_argument("--sl", type=float, help="Sepal length in cm")
    parser.add_argument("--sw", type=float, help="Sepal width in cm")
    parser.add_argument("--pl", type=float, help="Petal length in cm")
    parser.add_argument("--pw", type=float, help="Petal width in cm")
    return parser.parse_args()


def interactive_inputs() -> dict:
    print("\nEnter Iris flower measurements (in cm):")
    sl = float(input("Sepal length (example 5.1): ").strip())
    sw = float(input("Sepal width  (example 3.5): ").strip())
    pl = float(input("Petal length (example 1.4): ").strip())
    pw = float(input("Petal width  (example 0.2): ").strip())
    return {"sl": sl, "sw": sw, "pl": pl, "pw": pw}


def main():
    args = parse_args()
    values = {"sl": args.sl, "sw": args.sw, "pl": args.pl, "pw": args.pw}

    # If any value missing, go interactive.
    if any(v is None for v in values.values()):
        try:
            values = interactive_inputs()
        except ValueError as e:
            print("Invalid input. Please enter numeric values. Error:", e)
            return

    try:
        result = predict_species(values["sl"], values["sw"], values["pl"], values["pw"])
    except Exception as e:
        print("Prediction failed:", e)
        return

    print("\n=== PREDICTION RESULT ===")
    print("Input features:")
    for k, v in result["inputs"].items():
        print(f"  - {k}: {v}")
    print(f"\nPredicted species: {result['prediction']}")
    if "probabilities" in result:
        print("Class probabilities:")
        for cls, prob in result["probabilities"].items():
            print(f"  - {cls}: {prob:.4f}")
        print(f"Confidence: {result['confidence']:.4f}")


if __name__ == "__main__":
    main()
