"""
content_based.py

The "if you liked X, you'll probably like Y" engine. TF-IDF on a blob of
text per title (genres + director + cast + overview/description), then
cosine similarity between every pair of titles.

Works across both halves of the real catalog - TMDB movies and Netflix
series - since both got normalized down to the same genres/director/cast/
overview columns during data_prep.py, even though they came from two
completely different real datasets.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def build_tag_soup(df: pd.DataFrame) -> pd.Series:
    """
    Squash genres + director + cast + overview into one blob of text per
    title - this is what TF-IDF actually runs on.

    Real-world data is messy, so there's a bit of NaN-handling here that
    the old synthetic version didn't need (a good chunk of the Netflix
    series rows have no listed director, for instance).

    Genre tokens get repeated to bump their TF-IDF weight - genre is by
    far the strongest similarity signal we have, stronger than a couple
    of shared cast members or overlapping plot words.
    """
    genres = df["genres"].fillna("").str.replace("|", " ", regex=False).str.replace("-", "", regex=False)
    cast = df["cast"].fillna("").str.replace("|", " ", regex=False).str.replace(" ", "", regex=False)
    director = df["director"].fillna("").str.replace(" ", "", regex=False)
    overview = df["overview"].fillna("")

    genre_boost = (genres + " ") * 2
    soup = genre_boost + " " + director + " " + cast + " " + overview
    return soup.str.lower()


class ContentBasedRecommender:
    def __init__(self, catalog_df: pd.DataFrame):
        self.catalog = catalog_df.reset_index(drop=True)
        self.title_to_index = {t.lower(): i for i, t in enumerate(self.catalog["title"].astype(str))}

        # stop_words='english' strips "the", "and" etc so they don't drown
        # out the genre/cast words that actually carry signal
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=8000)
        soup = build_tag_soup(self.catalog)
        self.tfidf_matrix = self.vectorizer.fit_transform(soup)

        # ~7200 titles -> a 7200x7200 float32 similarity matrix is about
        # 200MB, which is fine to hold in memory for a project like this.
        # a catalog in the hundreds of thousands would need a nearest-
        # neighbor index (e.g. sklearn's NearestNeighbors with cosine
        # metric) instead of a dense matrix like this
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)

    def _resolve_title(self, title: str):
        key = title.lower().strip()
        if key in self.title_to_index:
            return self.title_to_index[key]

        candidates = [t for t in self.title_to_index if key in t]
        if candidates:
            return self.title_to_index[candidates[0]]
        return None

    def similar_titles(self, title: str, top_n=10):
        """given a title someone liked, return the most similar titles by content"""
        idx = self._resolve_title(title)
        if idx is None:
            return pd.DataFrame(columns=["title", "type", "similarity_score"])

        sim_scores = list(enumerate(self.similarity_matrix[idx]))
        sim_scores = [s for s in sim_scores if s[0] != idx]
        sim_scores.sort(key=lambda x: x[1], reverse=True)
        top = sim_scores[:top_n]

        rows = []
        for movie_idx, score in top:
            row = self.catalog.iloc[movie_idx]
            rows.append({
                "title": row["title"],
                "type": row["type"],
                "genres": row["genres"],
                "release_year": row["release_year"],
                "similarity_score": round(float(score), 4),
            })
        return pd.DataFrame(rows)

    def similarity_vector_for(self, title: str):
        """raw similarity row for a title - used by the hybrid module"""
        idx = self._resolve_title(title)
        if idx is None:
            return np.zeros(len(self.catalog))
        return self.similarity_matrix[idx]

    def profile_recommendations(self, liked_titles: list, top_n=10):
        """
        Average the similarity vectors across everything someone said they
        liked, then rank the rest of the catalog against that combined
        "taste profile" instead of just one seed title.
        """
        vectors = [self.similarity_vector_for(t) for t in liked_titles]
        vectors = [v for v in vectors if v.sum() > 0]
        if not vectors:
            return pd.DataFrame(columns=["title", "similarity_score"])

        combined = np.mean(vectors, axis=0)
        liked_indices = {self._resolve_title(t) for t in liked_titles}

        ranked = sorted(enumerate(combined), key=lambda x: x[1], reverse=True)
        ranked = [r for r in ranked if r[0] not in liked_indices]

        rows = []
        for idx, score in ranked[:top_n]:
            row = self.catalog.iloc[idx]
            rows.append({
                "title": row["title"],
                "type": row["type"],
                "genres": row["genres"],
                "similarity_score": round(float(score), 4),
            })
        return pd.DataFrame(rows)
