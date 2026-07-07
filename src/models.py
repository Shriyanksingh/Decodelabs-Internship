"""
models.py

Keeping this simple on purpose - three solid, well-known classifiers
instead of throwing the whole sklearn catalogue at the problem.
KNN because that's literally what the training deck teaches, Logistic
Regression as a fast linear baseline, and Random Forest because it
almost always gives a nice bump over the other two without much fuss.

Each one has a small param grid attached so train.py can run a
GridSearchCV over it instead of just guessing hyperparameters.
"""

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from . import config


def get_model_zoo():
    """
    Returns {model_name: (estimator, param_grid)}.
    Nothing fancy - just enough hyperparameter variety to make the
    tuning step meaningful.
    """
    zoo = {
        "K-Nearest Neighbors": (
            KNeighborsClassifier(),
            {
                "n_neighbors": [3, 5, 7, 9, 11, 15],
                "weights": ["uniform", "distance"],
            },
        ),
        "Logistic Regression": (
            LogisticRegression(max_iter=2000),
            {
                "C": [0.1, 1.0, 10.0],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=config.RANDOM_STATE),
            {
                "n_estimators": [100, 200],
                "max_depth": [None, 8, 15],
            },
        ),
    }
    return zoo
