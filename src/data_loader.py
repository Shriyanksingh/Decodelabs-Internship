"""
Dataset loading.

Both datasets here are real, well-known benchmark datasets - nothing
synthetic or generated:

  - 'iris'  : Fisher's classic 150-sample, 3-class flower dataset
  - 'wine'  : the UCI Wine Recognition dataset - 178 samples, 3 classes
              (cultivars), 13 chemical/physical measurements per sample.
              Used here instead of a generated dataset so the pipeline
              gets tested on a second *real* problem, not just Iris.

Both ship directly with scikit-learn (sklearn.datasets), so no internet
download is needed - they get written out to data/ as CSVs the first
time you run this, and reused after that.
"""
import os
import pandas as pd
from sklearn.datasets import load_iris, load_wine

from . import config


def generate_iris_csv():
    """Write the real Fisher Iris dataset out as a labeled CSV."""
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    df.columns = [
        "sepal_length_cm",
        "sepal_width_cm",
        "petal_length_cm",
        "petal_width_cm",
        "target",
    ]
    species_map = dict(enumerate(iris.target_names))
    df["species"] = df["target"].map(species_map)
    df = df.drop(columns=["target"])
    df.to_csv(config.DATASETS["iris"]["path"], index=False)
    return df


def generate_wine_csv():
    """
    Write the real UCI Wine Recognition dataset out as a labeled CSV.
    13 chemical measurements (alcohol, malic acid, flavanoids, proline,
    etc) used to tell apart wines grown from 3 different cultivars.
    """
    wine = load_wine(as_frame=True)
    df = wine.frame.copy()
    class_map = dict(enumerate(wine.target_names))
    df["cultivar"] = df["target"].map(class_map)
    df = df.drop(columns=["target"])
    df.to_csv(config.DATASETS["wine"]["path"], index=False)
    return df


def load_dataset(name: str) -> pd.DataFrame:
    """Load a dataset by name, generating its CSV first if it doesn't exist yet."""
    if name not in config.DATASETS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(config.DATASETS)}")

    path = config.DATASETS[name]["path"]
    if not os.path.exists(path):
        if name == "iris":
            return generate_iris_csv()
        elif name == "wine":
            return generate_wine_csv()

    return pd.read_csv(path)


def get_feature_target_split(df: pd.DataFrame, target_col: str):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


if __name__ == "__main__":
    iris_df = generate_iris_csv()
    wine_df = generate_wine_csv()
    print(f"Iris dataset: {iris_df.shape}")
    print(f"Wine dataset: {wine_df.shape}")
    print(wine_df["cultivar"].value_counts())
