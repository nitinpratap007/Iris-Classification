"""
Preprocessing for Iris dataset.

Steps:
- basic cleaning checks (missing values, duplicates)
- feature/target separation
- stratified train/test split
- processed data save (for transparency/reproducibility)

Note:
Scaling hum training pipeline ke andar karte hain (fit only on training data)
taaki data leakage na ho.
"""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    FEATURE_COLUMNS,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Perform basic cleaning checks and return cleaned dataframe."""
    clean_df = df.copy()

    # Missing values check
    missing = clean_df.isnull().sum().sum()
    if missing > 0:
        # Iris dataset me normally missing values nahi hote,
        # but real-world safety ke liye numeric columns ko median se fill kar dete.
        numeric_cols = clean_df.select_dtypes(include="number").columns
        clean_df[numeric_cols] = clean_df[numeric_cols].fillna(clean_df[numeric_cols].median())
        # Non-numeric me mode fill.
        non_numeric = clean_df.select_dtypes(exclude="number").columns
        for col in non_numeric:
            if clean_df[col].isnull().any():
                clean_df[col] = clean_df[col].fillna(clean_df[col].mode()[0])

    # Duplicate rows remove
    before = len(clean_df)
    clean_df = clean_df.drop_duplicates().reset_index(drop=True)
    after = len(clean_df)
    if after < before:
        print(f"Removed {before - after} duplicate rows.")

    # Basic validation: expected columns present?
    expected = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_cols = expected - set(clean_df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Ensure feature columns are numeric
    for col in FEATURE_COLUMNS:
        clean_df[col] = pd.to_numeric(clean_df[col], errors="raise")

    return clean_df


def split_data(df: pd.DataFrame):
    """Split into train/test with stratification."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,  # class proportion same rahe
    )
    return X_train, X_test, y_train, y_test


def save_processed_splits(X_train, X_test, y_train, y_test) -> None:
    """Save processed train/test splits as CSV."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_df = X_train.copy()
    train_df[TARGET_COLUMN] = y_train.values
    test_df = X_test.copy()
    test_df[TARGET_COLUMN] = y_test.values
    train_df.to_csv(PROCESSED_DATA_DIR / "train.csv", index=False)
    test_df.to_csv(PROCESSED_DATA_DIR / "test.csv", index=False)


def preprocess(df: pd.DataFrame):
    """Full preprocessing: clean + split + save."""
    cleaned = clean_data(df)
    X_train, X_test, y_train, y_test = split_data(cleaned)
    save_processed_splits(X_train, X_test, y_train, y_test)
    print("Preprocessing complete.")
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
    print("Train class distribution:")
    print(y_train.value_counts().to_string())
    return X_train, X_test, y_train, y_test
