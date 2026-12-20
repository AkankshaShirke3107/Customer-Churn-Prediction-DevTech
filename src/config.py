"""Central configuration for paths, column definitions, and ML settings.

Keeping shared constants in one file prevents mismatches between
preprocessing, training, evaluation, and the Streamlit application.
"""

from pathlib import Path

# Project root directory (one level above src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directories and files
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RAW_DATA_PATH = RAW_DATA_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CLEAN_DATA_PATH = PROCESSED_DATA_DIR / "telco_churn_clean.csv"

# Model artifacts
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "churn_model.pkl"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.pkl"

# Reports and visualizations
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
METRICS_PATH = REPORTS_DIR / "metrics.json"
EVALUATION_REPORT_PATH = REPORTS_DIR / "model_evaluation.txt"

# Reproducibility and split settings
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Target and identifier columns
ID_COLUMN = "customerID"
TARGET_COLUMN = "Churn"
POSITIVE_LABEL = "Yes"  # Positive class (1) = customer discontinued service

# Feature groups (after cleaning; SeniorCitizen is kept as binary numeric/categorical)
NUMERIC_FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

# Feature lists including engineered features created during training/inference
ENGINEERED_NUMERIC_FEATURES = [
    "num_addon_services",
    "avg_monthly_spend",
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
