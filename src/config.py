"""Paths and column definitions shared by every phase."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "heart_disease_uci.csv"
CLEAN_PATH = ROOT / "data" / "processed" / "heart_clean.csv"
REPORT_DIR = ROOT / "reports"

NUMERIC = ["age", "trestbps", "chol", "thalch", "oldpeak", "ca"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
FEATURES = NUMERIC + CATEGORICAL

TARGET = "disease"   # 1 if num > 0, else 0
GROUP = "dataset"    # hospital: used for splitting, never as a feature
NOT_FEATURES = ["id", "dataset", "num"]

# Phase 2: split and preprocessing
SEED = 42
TRAIN_HOSPITAL = "Cleveland"
INTERNAL_TEST_SIZE = 0.2
DROPPED = ["ca", "thal", "slope"]   # mostly missing outside Cleveland
MODEL_NUMERIC = [c for c in NUMERIC if c not in DROPPED]
MODEL_CATEGORICAL = [c for c in CATEGORICAL if c not in DROPPED]
MODEL_FEATURES = MODEL_NUMERIC + MODEL_CATEGORICAL
# Allowed values from the data dictionary, so a rare one is never "unknown" in a fold.
CATEGORIES = {
    "sex": ["Female", "Male"],
    "cp": ["asymptomatic", "atypical angina", "non-anginal", "typical angina"],
    "fbs": ["False", "True"],
    "restecg": ["lv hypertrophy", "normal", "st-t abnormality"],
    "exang": ["False", "True"],
}
SPLIT_DIR = ROOT / "data" / "processed" / "splits"
PREPROCESSOR_PATH = ROOT / "artifacts" / "preprocessor.joblib"

# Phase 3: model selection
CV_FOLDS = 5
CV_REPEATS = 10
MODEL_PATH = ROOT / "artifacts" / "model.joblib"

# Phase 4: testing
TARGET_SENSITIVITY = 0.85
BOOTSTRAPS = 2000
THRESHOLD_PATH = ROOT / "artifacts" / "threshold.json"
