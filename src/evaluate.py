"""
Evaluation: confusion matrices, precision/recall/F1 (macro + weighted),
ROC-AUC (multiclass, one-vs-rest), and a ranked leaderboard.

Directly implements the deck's "Output Validation" and "Strategic
Trade-offs" slides: accuracy alone is treated as insufficient.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize


def evaluate_model(estimator, X_test, y_test, class_names):
    y_pred = estimator.predict(X_test)

    metrics = {
        "y_pred": y_pred,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, y_pred, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(
            y_test, y_pred, target_names=[str(c) for c in class_names], zero_division=0
        ),
    }

    # Multiclass ROC-AUC (one-vs-rest) if the model supports predict_proba
    try:
        y_proba = estimator.predict_proba(X_test)
        y_test_bin = label_binarize(y_test, classes=list(range(len(class_names))))
        if y_test_bin.shape[1] == 1:  # binary edge case
            metrics["roc_auc_ovr"] = roc_auc_score(y_test, y_proba[:, 1])
        else:
            metrics["roc_auc_ovr"] = roc_auc_score(
                y_test_bin, y_proba, average="macro", multi_class="ovr"
            )
    except Exception:
        metrics["roc_auc_ovr"] = None

    return metrics


def build_leaderboard(results: dict, fitted: dict) -> pd.DataFrame:
    rows = []
    for name, m in results.items():
        rows.append({
            "model": name,
            "accuracy": round(m["accuracy"], 4),
            "precision_macro": round(m["precision_macro"], 4),
            "recall_macro": round(m["recall_macro"], 4),
            "f1_macro": round(m["f1_macro"], 4),
            "roc_auc_ovr": round(m["roc_auc_ovr"], 4) if m["roc_auc_ovr"] is not None else None,
            "cv_score_train": round(fitted[name]["cv_score"], 4) if fitted[name]["cv_score"] is not None else None,
        })
    df = pd.DataFrame(rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)
    return df
