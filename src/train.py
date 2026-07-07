"""
train.py

This is the main script - run it and it does everything:
load the data, clean/scale it, split into train and test, try out
our 3 models with a grid search on each, evaluate them properly
(not just accuracy), make some plots, and save whichever model
came out on top.

Usage:
    python -m src.train --dataset synthetic
    python -m src.train --dataset iris
"""
import argparse
import json
import time
import warnings

import joblib
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from . import config
from .data_loader import load_dataset, get_feature_target_split
from .preprocessing import Preprocessor, stratified_split
from .models import get_model_zoo
from .evaluate import evaluate_model, build_leaderboard
from .visualize import (
    plot_correlation_heatmap,
    plot_pairplot,
    plot_pca_projection,
    plot_knn_elbow,
    plot_confusion_matrices,
    plot_roc_curves,
    plot_leaderboard,
)

warnings.filterwarnings("ignore")


def run(dataset_name: str):
    print(f"\n{'='*60}\nTraining pipeline - dataset: {dataset_name}\n{'='*60}")

    # step 1 - load the data
    t0 = time.time()
    df = load_dataset(dataset_name)
    target_col = config.DATASETS[dataset_name]["target"]
    X_raw, y_raw = get_feature_target_split(df, target_col)
    print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns ({time.time()-t0:.2f}s)")

    # a couple of exploratory plots before we touch the data
    plot_correlation_heatmap(df, target_col, dataset_name)
    plot_pairplot(df, target_col, dataset_name)

    # step 2 - scale + split (stratified so class balance is kept in both sets)
    pre = Preprocessor()
    X_scaled, y_encoded = pre.fit_transform(X_raw, y_raw)
    X_train, X_test, y_train, y_test = stratified_split(X_scaled, y_encoded)
    print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}, "
          f"Classes: {len(pre.label_encoder.classes_)}")

    plot_pca_projection(X_scaled, y_encoded, pre.label_encoder, dataset_name)
    plot_knn_elbow(X_train, y_train, X_test, y_test, dataset_name)

    # step 3 - train + tune each model in the zoo
    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    zoo = get_model_zoo()
    fitted = {}

    for name, (estimator, grid) in zoo.items():
        t1 = time.time()
        search = GridSearchCV(estimator, grid, cv=cv, scoring="f1_macro", n_jobs=-1)
        search.fit(X_train, y_train)
        fitted[name] = {
            "estimator": search.best_estimator_,
            "best_params": search.best_params_,
            "cv_score": search.best_score_,
        }
        print(f"{name:<22s} best CV f1_macro={search.best_score_:.4f} "
              f"({time.time()-t1:.1f}s) -> {search.best_params_}")

    # step 4 - see how each model actually does on data it hasn't seen
    results = {}
    for name, info in fitted.items():
        results[name] = evaluate_model(info["estimator"], X_test, y_test, pre.label_encoder.classes_)

    plot_confusion_matrices(results, dataset_name)
    plot_roc_curves(fitted, X_test, y_test, pre.label_encoder.classes_, dataset_name)

    leaderboard = build_leaderboard(results, fitted)
    leaderboard.to_csv(config.LEADERBOARD_PATH, index=False)
    plot_leaderboard(leaderboard, dataset_name)

    print("\n" + leaderboard.to_string(index=False))

    # step 5 - keep the best one
    best_name = leaderboard.iloc[0]["model"]
    best_estimator = fitted[best_name]["estimator"]

    joblib.dump(best_estimator, config.BEST_MODEL_PATH)
    joblib.dump(pre.scaler, config.SCALER_PATH)
    joblib.dump(pre.label_encoder, config.LABEL_ENCODER_PATH)

    metadata = {
        "dataset": dataset_name,
        "best_model": best_name,
        "feature_names": pre.feature_names_,
        "classes": list(pre.label_encoder.classes_),
        "test_f1_macro": float(leaderboard.iloc[0]["f1_macro"]),
        "test_accuracy": float(leaderboard.iloc[0]["accuracy"]),
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(config.METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nWinner: {best_name} -> saved to {config.BEST_MODEL_PATH}")
    print(f"Plots saved to {config.OUTPUT_DIR}")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["iris", "wine"], default="wine")
    args = parser.parse_args()
    run(args.dataset)
