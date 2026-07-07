"""
Flask inference service for the trained classification model.

Endpoints:
  GET  /               -> HTML form for manual testing
  POST /predict        -> JSON API: {"features": [f1, f2, ...]} -> prediction
  GET  /metadata        -> model metadata (feature names, classes, metrics)
"""
import json
import os
import sys

from flask import Flask, request, jsonify, render_template

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config
from src.predict_cli import predict, load_artifacts

app = Flask(__name__)


@app.route("/")
def index():
    try:
        _, _, _, metadata = load_artifacts()
    except FileNotFoundError:
        return (
            "<h2>No trained model found.</h2>"
            "<p>Run <code>python -m src.train --dataset synthetic</code> first.</p>"
        )
    return render_template("index.html", metadata=metadata)


@app.route("/predict", methods=["POST"])
def predict_route():
    try:
        if request.is_json:
            features = request.json.get("features")
        else:
            raw = request.form.get("features", "")
            features = [float(x) for x in raw.split(",") if x.strip() != ""]

        if not features:
            return jsonify({"error": "No features provided"}), 400

        result = predict(features)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400


@app.route("/metadata")
def metadata_route():
    try:
        _, _, _, metadata = load_artifacts()
        return jsonify(metadata)
    except FileNotFoundError:
        return jsonify({"error": "Model not trained yet"}), 404


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
