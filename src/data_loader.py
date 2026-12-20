"""
Data loading utilities.

Dataset source:
- UCI Iris Dataset (Fisher, 1936), accessed via scikit-learn's built-in loader.
- scikit-learn copies the dataset from UCI ML Repository.
- Reference: https://archive.ics.uci.edu/dataset/53/iris

Yeh script:
1. sklearn se Iris dataset load karti hai
2. Use ek clean CSV me save karti hai (data/raw/iris.csv)
3. CSV ko DataFrame ke form me wapas load kar sakti hai
"""

from __future__ import annotations

import pandas as pd
from sklearn.datasets import load_iris

from src.config import RAW_DATA_DIR, RAW_DATA_FILE


def download_and_save_iris() -> pd.DataFrame:
    """Load Iris dataset from sklearn and save it as CSV."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    iris = load_iris(as_frame=True)
    df = iris.frame.copy()

    # sklearn frame me target numeric hota hai (0,1,2). Hum readable species name add karte hain.
    df["species"] = df["target"].map(dict(enumerate(iris.target_names)))
    # Original numeric target column ko rename karke rakh lete hain (useful for reference).
    df = df.rename(columns={"target": "species_id"})

    # Column names ko simple snake_case me rakhte hain.
    df = df.rename(
        columns={
            "sepal length (cm)": "sepal_length",
            "sepal width (cm)": "sepal_width",
            "petal length (cm)": "petal_length",
            "petal width (cm)": "petal_width",
        }
    )

    # Column order clean rakho.
    df = df[
        [
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width",
            "species_id",
            "species",
        ]
    ]

    df.to_csv(RAW_DATA_FILE, index=False)
    return df


def load_iris_csv() -> pd.DataFrame:
    """Load the saved CSV. If CSV missing hai to pehle create karo."""
    if not RAW_DATA_FILE.exists():
        return download_and_save_iris()

    df = pd.read_csv(RAW_DATA_FILE)
    return df


def get_dataset_info(df: pd.DataFrame) -> dict:
    """Return basic dataset info for logging/reporting."""
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "missing_values": df.isnull().sum().to_dict(),
        "duplicates": int(df.duplicated().sum()),
        "species_counts": df["species"].value_counts().to_dict() if "species" in df.columns else {},
    }


if __name__ == "__main__":
    df = download_and_save_iris()
    info = get_dataset_info(df)
    print("Iris dataset saved to:", RAW_DATA_FILE)
    print("Rows:", info["rows"])
    print("Columns:", info["columns"])
    print("Species counts:", info["species_counts"])
