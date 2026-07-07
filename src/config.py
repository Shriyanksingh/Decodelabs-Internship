"""
Central configuration for the classification pipeline.
"""
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

DATASETS = {
    "iris": {
        "path": os.path.join(DATA_DIR, "iris.csv"),
        "target": "species",
    },
    "wine": {
        "path": os.path.join(DATA_DIR, "wine.csv"),
        "target": "cultivar",
    },
}

BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_model.joblib")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.joblib")
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.joblib")
LEADERBOARD_PATH = os.path.join(OUTPUT_DIR, "model_leaderboard.csv")
METADATA_PATH = os.path.join(MODEL_DIR, "metadata.json")
