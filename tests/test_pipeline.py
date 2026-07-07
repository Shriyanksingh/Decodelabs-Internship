"""
Pytest suite covering the data/preprocessing/model layers of the pipeline.
Both datasets used here (Iris, Wine) are real benchmark datasets bundled
with scikit-learn - nothing generated or simulated.

Run with: pytest -v
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_loader import get_feature_target_split, generate_iris_csv, generate_wine_csv
from src.preprocessing import Preprocessor, stratified_split
from src.models import get_model_zoo
from src import config


@pytest.fixture(scope="module")
def iris_df():
    return generate_iris_csv()


@pytest.fixture(scope="module")
def wine_df():
    return generate_wine_csv()


def test_iris_shape(iris_df):
    assert iris_df.shape[0] == 150
    assert "species" in iris_df.columns
    assert iris_df["species"].nunique() == 3


def test_wine_shape(wine_df):
    assert wine_df.shape[0] == 178
    assert "cultivar" in wine_df.columns
    assert wine_df["cultivar"].nunique() == 3


def test_no_missing_values(iris_df, wine_df):
    assert iris_df.isnull().sum().sum() == 0
    assert wine_df.isnull().sum().sum() == 0


def test_preprocessing_shapes(wine_df):
    X, y = get_feature_target_split(wine_df, "cultivar")
    pre = Preprocessor()
    X_scaled, y_encoded = pre.fit_transform(X, y)
    assert X_scaled.shape == X.shape
    assert len(y_encoded) == len(y)
    # StandardScaler => mean ~0, std ~1
    assert np.allclose(X_scaled.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(X_scaled.std(axis=0), 1, atol=1e-6)


def test_stratified_split_proportions(wine_df):
    X, y = get_feature_target_split(wine_df, "cultivar")
    pre = Preprocessor()
    X_scaled, y_encoded = pre.fit_transform(X, y)
    X_train, X_test, y_train, y_test = stratified_split(X_scaled, y_encoded, test_size=0.2)

    total = len(y_encoded)
    assert abs(len(y_test) / total - 0.2) < 0.05

    train_props = np.bincount(y_train) / len(y_train)
    test_props = np.bincount(y_test) / len(y_test)
    assert np.allclose(train_props, test_props, atol=0.15)


@pytest.mark.parametrize("name", list(get_model_zoo().keys()))
def test_each_model_trains_and_predicts(name, wine_df):
    """Every model in the zoo must fit + predict without error."""
    X, y = get_feature_target_split(wine_df, "cultivar")
    pre = Preprocessor()
    X_scaled, y_encoded = pre.fit_transform(X, y)
    X_train, X_test, y_train, y_test = stratified_split(X_scaled, y_encoded, test_size=0.3)

    estimator, _ = get_model_zoo()[name]
    estimator.fit(X_train, y_train)
    preds = estimator.predict(X_test)
    assert len(preds) == len(y_test)
    assert set(np.unique(preds)).issubset(set(np.unique(y_encoded)))
