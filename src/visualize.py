"""
All plotting for the pipeline. Every figure is saved as a PNG into
config.OUTPUT_DIR so results are inspectable without re-running anything.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
from sklearn.decomposition import PCA

from . import config

sns.set_theme(style="whitegrid")


def _save(fig, name):
    path = os.path.join(config.OUTPUT_DIR, name)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_correlation_heatmap(df, target_col, dataset_name):
    numeric_df = df.drop(columns=[target_col]).select_dtypes(include=[np.number])
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title(f"{dataset_name} — Feature Correlation Heatmap")
    return _save(fig, f"{dataset_name}_correlation_heatmap.png")


def plot_pairplot(df, target_col, dataset_name, max_features=5):
    numeric_cols = df.drop(columns=[target_col]).select_dtypes(include=[np.number]).columns[:max_features]
    subset = df[list(numeric_cols) + [target_col]]
    g = sns.pairplot(subset, hue=target_col, diag_kind="kde", plot_kws={"alpha": 0.6, "s": 25})
    g.fig.suptitle(f"{dataset_name} — Pairwise Feature Relationships", y=1.02)
    path = os.path.join(config.OUTPUT_DIR, f"{dataset_name}_pairplot.png")
    g.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(g.fig)
    return path


def plot_pca_projection(X_scaled, y_encoded, label_encoder, dataset_name):
    pca = PCA(n_components=2, random_state=config.RANDOM_STATE)
    projected = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(7, 6))
    classes = np.unique(y_encoded)
    palette = sns.color_palette("husl", len(classes))
    for cls, color in zip(classes, palette):
        mask = y_encoded == cls
        ax.scatter(projected[mask, 0], projected[mask, 1], label=label_encoder.classes_[cls],
                   alpha=0.7, s=35, color=color)
    ax.set_xlabel(f"PC1 ({explained[0]*100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({explained[1]*100:.1f}% variance)")
    ax.set_title(f"{dataset_name} — PCA Projection (2D)")
    ax.legend()
    _save(fig, f"{dataset_name}_pca_projection.png")
    return projected, explained, pca


def plot_knn_elbow(X_train, y_train, X_test, y_test, dataset_name, k_max=30):
    """
    The deck's 'Tuning the Engine: Choosing K' elbow curve, computed for real
    against the held-out test set.
    """
    k_values = list(range(1, k_max + 1))
    error_rates = []
    for k in k_values:
        knn = KNeighborsClassifier(n_neighbors=k)
        knn.fit(X_train, y_train)
        preds = knn.predict(X_test)
        error_rates.append(1 - accuracy_score(y_test, preds))

    best_k = k_values[int(np.argmin(error_rates))]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_values, error_rates, marker="o", markersize=4)
    ax.axvline(best_k, color="crimson", linestyle="--", label=f"Optimal K = {best_k}")
    ax.set_xlabel("K value")
    ax.set_ylabel("Error rate")
    ax.set_title(f"{dataset_name} — KNN Elbow Curve")
    ax.legend()
    _save(fig, f"{dataset_name}_knn_elbow.png")
    return best_k


def plot_confusion_matrices(results: dict, dataset_name):
    n = len(results)
    ncols = 3
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
    axes = np.array(axes).reshape(-1)

    for ax, (name, m) in zip(axes, results.items()):
        cm = m["confusion_matrix"]
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
        sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues", ax=ax, cbar=False)
        ax.set_title(f"{name}\n(acc={m['accuracy']:.3f}, f1={m['f1_macro']:.3f})", fontsize=10)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    for ax in axes[len(results):]:
        ax.axis("off")

    fig.suptitle(f"{dataset_name} — Normalized Confusion Matrices (All Models)", fontsize=14)
    fig.tight_layout()
    return _save(fig, f"{dataset_name}_confusion_matrices.png")


def plot_roc_curves(fitted: dict, X_test, y_test, class_names, dataset_name):
    n_classes = len(class_names)
    y_test_bin = label_binarize(y_test, classes=list(range(n_classes)))

    fig, ax = plt.subplots(figsize=(8, 7))
    for name, info in fitted.items():
        estimator = info["estimator"]
        if not hasattr(estimator, "predict_proba"):
            continue
        try:
            y_score = estimator.predict_proba(X_test)
            fpr, tpr, _ = roc_curve(y_test_bin.ravel(), y_score.ravel())
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, label=f"{name} (micro-AUC={roc_auc:.3f})", linewidth=1.8)
        except Exception:
            continue

    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"{dataset_name} — Micro-Averaged ROC Curves (One-vs-Rest)")
    ax.legend(fontsize=8)
    return _save(fig, f"{dataset_name}_roc_curves.png")


def plot_leaderboard(leaderboard: pd.DataFrame, dataset_name):
    fig, ax = plt.subplots(figsize=(9, 5))
    order = leaderboard.sort_values("f1_macro")
    bars = ax.barh(order["model"], order["f1_macro"], color=sns.color_palette("viridis", len(order)))
    ax.set_xlabel("F1 Score (macro)")
    ax.set_title(f"{dataset_name} — Model Leaderboard")
    for bar, val in zip(bars, order["f1_macro"]):
        ax.text(val + 0.005, bar.get_y() + bar.get_height() / 2, f"{val:.3f}", va="center", fontsize=9)
    return _save(fig, f"{dataset_name}_leaderboard.png")
