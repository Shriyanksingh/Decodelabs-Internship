"""
Command-line inference against the persisted best model.

Example:
    python -m src.predict_cli --dataset iris --features "5.1,3.5,1.4,0.2"
"""
import argparse
import json

import joblib
import numpy as np

from . import config


def load_artifacts():
    model = joblib.load(config.BEST_MODEL_PATH)
    scaler = joblib.load(config.SCALER_PATH)
    label_encoder = joblib.load(config.LABEL_ENCODER_PATH)
    with open(config.METADATA_PATH) as f:
        metadata = json.load(f)
    return model, scaler, label_encoder, metadata


def predict(features: list):
    model, scaler, label_encoder, metadata = load_artifacts()
    X = np.array(features, dtype=float).reshape(1, -1)
    expected = len(metadata["feature_names"])
    if X.shape[1] != expected:
        raise ValueError(
            f"Expected {expected} features ({metadata['feature_names']}), got {X.shape[1]}"
        )
    X_scaled = scaler.transform(X)
    pred_encoded = model.predict(X_scaled)[0]
    pred_label = label_encoder.inverse_transform([pred_encoded])[0]

    proba = None
    if hasattr(model, "predict_proba"):
        proba_arr = model.predict_proba(X_scaled)[0]
        proba = {cls: round(float(p), 4) for cls, p in zip(label_encoder.classes_, proba_arr)}

    return {
        "prediction": pred_label,
        "probabilities": proba,
        "model_used": metadata["best_model"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", required=True, help="Comma-separated feature values")
    args = parser.parse_args()
    feats = [float(x) for x in args.features.split(",")]
    result = predict(feats)
    print(json.dumps(result, indent=2))
