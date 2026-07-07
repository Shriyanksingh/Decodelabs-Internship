"""
collaborative.py

The other half of the recommendation logic - this one ignores what a
movie is *about* and just looks at rating patterns. If a bunch of users
who rate things similarly to you also loved some show you haven't seen,
that show gets pushed up your list.

Doing this with matrix factorization (SVD on the user-item ratings
matrix) rather than a naive "find similar users and average their
ratings" approach, mostly because it scales better and handles the
sparsity of a real ratings matrix more gracefully.
"""

import numpy as np
import pandas as pd
from scipy.sparse.linalg import svds

from . import config


class CollaborativeRecommender:
    def __init__(self, ratings_df: pd.DataFrame, catalog_df: pd.DataFrame, n_factors=config.SVD_FACTORS):
        self.catalog = catalog_df.reset_index(drop=True)
        self.movie_id_to_index = {mid: i for i, mid in enumerate(self.catalog["movie_id"])}

        # pivot into a proper user x movie matrix. most cells will be
        # NaN since no user has watched everything - that's expected,
        # real world ratings matrices are like 99% empty
        self.rating_matrix = ratings_df.pivot_table(
            index="user_id", columns="movie_id", values="rating"
        )

        self.user_ids = list(self.rating_matrix.index)
        self.user_id_to_row = {uid: i for i, uid in enumerate(self.user_ids)}

        # mean-center each user's ratings before filling gaps with 0 --
        # this stops "generous raters" and "harsh raters" from throwing
        # off the factorization (a 3/5 from a harsh critic might mean
        # the same thing as a 4.5/5 from someone who rates everything high)
        self.user_means = self.rating_matrix.mean(axis=1)
        matrix_filled = self.rating_matrix.sub(self.user_means, axis=0).fillna(0).values

        # reindex columns of the filled matrix to match the catalog's
        # movie_id ordering so everything lines up later
        rated_movie_ids = list(self.rating_matrix.columns)
        self.rated_movie_ids = rated_movie_ids

        n_factors = min(n_factors, min(matrix_filled.shape) - 1)
        U, sigma, Vt = svds(matrix_filled, k=n_factors)
        sigma_diag = np.diag(sigma)

        # this reconstructs the full (dense) predicted-ratings matrix.
        # for a huge platform you wouldn't materialize the whole thing
        # like this, but for our catalog size it's totally fine and a
        # lot easier to reason about
        self.predicted_ratings = np.dot(np.dot(U, sigma_diag), Vt) + self.user_means.values.reshape(-1, 1)

    def _get_user_predictions(self, user_id):
        if user_id not in self.user_id_to_row:
            return None
        row_idx = self.user_id_to_row[user_id]
        preds = self.predicted_ratings[row_idx]
        return pd.Series(preds, index=self.rated_movie_ids)

    def recommend_for_user(self, user_id, top_n=10, exclude_watched=True):
        """
        Standard collaborative filtering recommendation - predict a score
        for every movie this user hasn't already rated, sort, return top N.
        """
        preds = self._get_user_predictions(user_id)
        if preds is None:
            # brand new user, no ratings history -> nothing we can do here.
            # (the hybrid module falls back to popularity in this case)
            return pd.DataFrame(columns=["title", "predicted_rating"])

        if exclude_watched:
            watched = set(self.rating_matrix.loc[user_id].dropna().index)
            preds = preds.drop(labels=[m for m in watched if m in preds.index], errors="ignore")

        preds_sorted = preds.sort_values(ascending=False).head(top_n)

        rows = []
        for movie_id, score in preds_sorted.items():
            if movie_id not in self.movie_id_to_index:
                continue
            movie = self.catalog.iloc[self.movie_id_to_index[movie_id]]
            rows.append({
                "title": movie["title"],
                "genres": movie["genres"],
                "predicted_rating": round(float(score), 2),
            })
        return pd.DataFrame(rows)

    def score_vector_for_user(self, user_id):
        """
        Returns predicted scores for every movie in the catalog (aligned
        to catalog row order), used by the hybrid recommender to blend
        with content-based scores. Movies never rated by anyone just get
        a neutral score of 0.
        """
        preds = self._get_user_predictions(user_id)
        full_vector = np.zeros(len(self.catalog))
        if preds is None:
            return full_vector

        for movie_id, score in preds.items():
            if movie_id in self.movie_id_to_index:
                full_vector[self.movie_id_to_index[movie_id]] = score
        return full_vector
