"""
Configuration file for Iris Flower Classification project.
Is file me saare important paths aur constants ek jagah rakhe hain,
taaki baaki code me hard-coded paths na likhne padein.
"""

from pathlib import Path

# Project root = Project-1-Iris-Classification folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data folders
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Output folders
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"

# Model folder
MODELS_DIR = PROJECT_ROOT / "models"

# File paths
RAW_DATA_FILE = RAW_DATA_DIR / "iris.csv"
MODEL_FILE = MODELS_DIR / "iris_best_model.joblib"
METRICS_FILE = METRICS_DIR / "metrics.json"
COMPARISON_FILE = METRICS_DIR / "model_comparison.csv"

# ML settings
RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_COLUMN = "species"
FEATURE_COLUMNS = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
SPECIES_NAMES = ["setosa", "versicolor", "virginica"]
