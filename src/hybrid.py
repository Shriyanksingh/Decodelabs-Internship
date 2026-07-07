"""
hybrid.py

Glues the content-based and collaborative engines together, and handles
the cold-start problem (brand new user, no ratings yet).

Two real-world wrinkles worth calling out:

1. MovieLens (our collaborative-filtering ratings source) only covers
   movies, not TV shows, so the collaborative signal only exists for the
   movie half of the catalog. Series recommendations lean on content-based
   similarity, plus whatever real popularity data is available (see #2).

2. The series catalog itself is pulled from three streaming platforms
   (Netflix, Amazon Prime, Disney+), then partially enriched with real
   IMDb rating/vote data by title match - which only successfully matched
   a few hundred of the ~4,600 series. So popularity-based series ranking
   is real where it exists, and falls back to recency where it doesn't.

Neither of these is a shortcut taken for convenience - it's the actual
shape of the data, and handling that kind of source-to-source asymmetry
honestly is part of what a real hybrid recommender has to do.

Cold-start strategy:
  - known user (has MovieLens rating history) -> blend content + collaborative
  - new user, but told us favorite genres      -> content-based, seeded from
                                                    their favorite genres
  - nothing known at all                        -> trending fallback
"""

import numpy as np
import pandas as pd

from . import config
from .content_based import ContentBasedRecommender
from .collaborative import CollaborativeRecommender


class HybridRecommender:
    def __init__(self, catalog_df: pd.DataFrame, ratings_df: pd.DataFrame):
        self.catalog = catalog_df.reset_index(drop=True)
        self.content_model = ContentBasedRecommender(self.catalog)
        self.collab_model = CollaborativeRecommender(ratings_df, self.catalog)
        self.ratings_df = ratings_df

        # popularity proxy, real TMDB numbers where we have them (movies).
        # Netflix's public dataset doesn't expose vote counts for series,
        # so those come out to 0 here rather than a made-up number - see
        # trending() below for how series still get surfaced despite that
        vote_avg = self.catalog["vote_average"].fillna(0)
        vote_cnt = self.catalog["vote_count"].fillna(0)
        self.catalog["_popularity_score"] = vote_avg * np.log1p(vote_cnt)

    def trending(self, top_n=10, genre_filter=None, content_type=None):
        """
        Popularity fallback for when we know nothing about someone.

        Sorts by real popularity first (TMDB numbers for movies, IMDb
        numbers for however many series matched during data_prep.py),
        falling back to recency as a tiebreaker for anything without a
        real popularity number - which, honestly, is most of the series
        catalog. Only ~330 of the ~4,600 series matched an IMDb title,
        so don't be surprised if trending series skews toward shows
        popular enough to have shown up in that IMDb scrape too.
        """
        pool = self.catalog
        if content_type:
            pool = pool[pool["type"] == content_type]
        if genre_filter:
            pool = pool[pool["genres"].str.contains(genre_filter, case=False, na=False)]

        top = pool.sort_values(
            ["_popularity_score", "release_year"], ascending=[False, False]
        ).head(top_n)

        cols = ["title", "type", "genres", "release_year", "vote_average", "vote_count"]
        return top[cols].reset_index(drop=True)

    def recommend_for_known_user(self, user_id, top_n=10,
                                  content_weight=config.DEFAULT_CONTENT_WEIGHT,
                                  collab_weight=config.DEFAULT_COLLAB_WEIGHT):
        """
        Main path for a user with real MovieLens rating history. Blends
        both signals - weights are configurable, in practice you'd A/B
        test this against real engagement rather than hardcode a split.
        """
        collab_scores = self.collab_model.score_vector_for_user(user_id)

        user_ratings = self.ratings_df[self.ratings_df["user_id"] == user_id]
        liked = user_ratings[user_ratings["rating"] >= 4.0]

        if len(liked) == 0:
            content_scores = np.zeros(len(self.catalog))
        else:
            liked_titles = []
            for mid in liked["movie_id"]:
                match = self.catalog[self.catalog["movie_id"] == mid]
                if not match.empty:
                    liked_titles.append(match.iloc[0]["title"])
            vectors = [self.content_model.similarity_vector_for(t) for t in liked_titles]
            content_scores = np.mean(vectors, axis=0) if vectors else np.zeros(len(self.catalog))

        # different scales (collab ~ 0.5-5 stars, content ~ 0-1 cosine) so
        # normalize both to 0-1 before blending, otherwise one signal just
        # steamrolls the other
        content_norm = _normalize(content_scores)
        collab_norm = _normalize(collab_scores)
        blended = content_weight * content_norm + collab_weight * collab_norm

        watched_ids = set(user_ratings["movie_id"])
        watched_mask = self.catalog["movie_id"].isin(watched_ids).values
        blended[watched_mask] = -1  # don't recommend what they've already rated

        top_idx = np.argsort(blended)[::-1][:top_n]
        rows = []
        for idx in top_idx:
            row = self.catalog.iloc[idx]
            rows.append({
                "title": row["title"],
                "type": row["type"],
                "genres": row["genres"],
                "vote_average": row["vote_average"],
                "hybrid_score": round(float(blended[idx]), 4),
            })
        return pd.DataFrame(rows)

    def recommend_for_new_user(self, favorite_genres: list, top_n=10, content_type=None):
        """
        Cold start path: no watch history, but the user told us a few
        genres they like. We build a taste profile out of the most
        popular/recent matching titles and rank the rest against it.
        """
        genre_str = "|".join(favorite_genres)
        pool = self.catalog
        if content_type:
            pool = pool[pool["type"] == content_type]

        seed_pool = pool[pool["genres"].str.contains(genre_str, case=False, na=False)]
        if seed_pool.empty:
            seed_pool = pool[pool["genres"].apply(
                lambda g: isinstance(g, str) and any(fg in g for fg in favorite_genres)
            )]
        if seed_pool.empty:
            return self.trending(top_n=top_n, content_type=content_type)

        # rank seeds by real popularity where we have it, recency as tiebreaker/
        # fallback for series
        seed_titles = seed_pool.sort_values(
            ["_popularity_score", "release_year"], ascending=[False, False]
        ).head(5)["title"].tolist()

        return self.content_model.profile_recommendations(seed_titles, top_n=top_n)

    def recommend(self, user_id=None, favorite_genres=None, top_n=10):
        """single entry point that figures out which cold/warm-start path applies"""
        if user_id is not None and user_id in self.collab_model.user_id_to_row:
            return self.recommend_for_known_user(user_id, top_n=top_n)
        elif favorite_genres:
            return self.recommend_for_new_user(favorite_genres, top_n=top_n)
        else:
            return self.trending(top_n=top_n)


def _normalize(vec: np.ndarray):
    """min-max normalize to [0, 1], guarding the all-same-value edge case"""
    vmin, vmax = vec.min(), vec.max()
    if vmax - vmin < 1e-9:
        return np.zeros_like(vec)
    return (vec - vmin) / (vmax - vmin)
