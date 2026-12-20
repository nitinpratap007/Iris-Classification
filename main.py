"""
Main entry point for Iris Flower Classification project.

Run from project root:
    python main.py

Yeh script pura pipeline chalati hai:
1. Dataset load/save
2. EDA + plots
3. Preprocessing + train/test split
4. Model training + comparison + tuning
5. Evaluation + confusion matrix
6. Sample prediction
"""

from src.data_loader import download_and_save_iris, get_dataset_info
from src.eda import run_eda
from src.evaluate_model import evaluate_saved_model
from src.predict import predict_species
from src.preprocess import preprocess
from src.train_model import train


def main():
    print("=" * 60)
    print("IRIS FLOWER CLASSIFICATION - FULL PIPELINE")
    print("=" * 60)

    # Step 1: Load dataset
    print("\n[1/6] Loading dataset...")
    df = download_and_save_iris()
    info = get_dataset_info(df)
    print(f"Dataset loaded. Rows={info['rows']}, Columns={info['columns']}")
    print(f"Species counts: {info['species_counts']}")

    # Step 2: EDA
    print("\n[2/6] Running EDA...")
    run_eda(df)

    # Step 3: Preprocess
    print("\n[3/6] Preprocessing...")
    X_train, X_test, y_train, y_test = preprocess(df)

    # Step 4: Train
    print("\n[4/6] Training and comparing models...")
    result = train(X_train, X_test, y_train, y_test)

    # Step 5: Evaluate saved model
    print("\n[5/6] Evaluating saved model...")
    evaluate_saved_model(X_test, y_test)

    # Step 6: Sample prediction
    print("\n[6/6] Sample prediction demo...")
    sample = predict_species(5.1, 3.5, 1.4, 0.2)
    print("Sample input: sepal_length=5.1, sepal_width=3.5, petal_length=1.4, petal_width=0.2")
    print("Predicted species:", sample["prediction"])
    if "probabilities" in sample:
        print("Probabilities:", sample["probabilities"])

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("Check outputs/figures, outputs/metrics, and models/ folders.")
    print("=" * 60)


if __name__ == "__main__":
    main()
