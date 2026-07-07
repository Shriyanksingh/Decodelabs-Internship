"""
Preprocessing: imputation, scaling, stratified splitting, and PCA
projection for visualization -- the "Gatekeeper Rule: Scaling" and
"Structural Integrity: The Split" slides, implemented properly.
"""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA

from . import config


class Preprocessor:
    def __init__(self):
        self.imputer = SimpleImputer(strategy="mean")
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names_ = None

    def fit_transform(self, X: pd.DataFrame, y: pd.Series):
        self.feature_names_ = list(X.columns)
        X_imputed = self.imputer.fit_transform(X)
        X_scaled = self.scaler.fit_transform(X_imputed)
        y_encoded = self.label_encoder.fit_transform(y)
        return X_scaled, y_encoded

    def transform(self, X: pd.DataFrame):
        X_imputed = self.imputer.transform(X)
        X_scaled = self.scaler.transform(X_imputed)
        return X_scaled

    def inverse_label(self, y_encoded):
        return self.label_encoder.inverse_transform(y_encoded)


def stratified_split(X, y, test_size=config.TEST_SIZE, random_state=config.RANDOM_STATE):
    """
    Shuffle + stratified 80/20 split, exactly matching the deck's
    'Structural Integrity: The Split' guidance (randomize before splitting
    to remove order bias; stratify so both splits keep class proportions).
    """
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
        shuffle=True,
    )


def pca_project(X_scaled, n_components=2, random_state=config.RANDOM_STATE):
    pca = PCA(n_components=n_components, random_state=random_state)
    projected = pca.fit_transform(X_scaled)
    explained = pca.explained_variance_ratio_
    return projected, explained, pca
