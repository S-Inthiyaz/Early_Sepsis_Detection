import os
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "sepsis_icu_data.csv")
MODEL_PATH = os.path.join(BASE_DIR, "models", "lstm_model.h5")
METRICS_PATH = os.path.join(BASE_DIR, "models", "metrics.json")
SCALER_PATH = os.path.join(BASE_DIR, "models", "scaler.pkl")
SEQ_LENGTH = 5
FEATURE_COLUMNS = [
    "age",
    "bmi",
    "hr_mean",
    "sbp_mean",
    "temp_celsius_mean",
    "spo2_mean",
    "respiratory_rate_mean",
    "wbc",
    "lactate_mmol",
    "creatinine",
    "sofa_score",
    "qsofa"
]
TARGET_COLUMN = "sepsis_label"