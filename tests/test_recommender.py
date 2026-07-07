"""
test_recommender.py

Basic sanity tests - not trying to prove the recommendations are "good"
(that's what evaluation.py's precision/recall is for), just making sure
nothing is fundamentally broken: data loads, shapes make sense, and each
piece of the pipeline runs without blowing up.

Run with: pytest -v
"""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import config
from src.content_based import ContentBasedRecommender
from src.collaborative import CollaborativeRecommender
from src.hybrid import HybridRecommender


@pytest.fixture(scope="module")
def catalog():
    return pd.read_csv(config.CATALOG_PATH)


@pytest.fixture(scope="module")
def ratings():
    return pd.read_csv(config.RATINGS_PATH)


@pytest.fixture(scope="module")
def content_model(catalog):
    return ContentBasedRecommender(catalog)


@pytest.fixture(scope="module")
def hybrid_model(catalog, ratings):
    return HybridRecommender(catalog, ratings)


def test_catalog_loaded_ok(catalog):
    assert len(catalog) > 100
    assert "title" in catalog.columns
    # a movie and a series can legitimately share the same title in real
    # data (remakes, adaptations, etc) - what actually matters is that
    # movie_id itself is unique, since that's our real primary key
    assert catalog["movie_id"].is_unique


def test_ratings_reference_real_movies(catalog, ratings):
    valid_ids = set(catalog["movie_id"])
    assert set(ratings["movie_id"]).issubset(valid_ids)


def test_content_similarity_returns_results(content_model, catalog):
    sample_title = catalog.iloc[0]["title"]
    similar = content_model.similar_titles(sample_title, top_n=5)
    assert len(similar) == 5
    # a title should never recommend itself
    assert sample_title not in similar["title"].values


def test_content_similarity_unknown_title(content_model):
    result = content_model.similar_titles("this movie definitely does not exist xyz123", top_n=5)
    assert result.empty


def test_similar_titles_share_genres_more_often_than_not(content_model, catalog):
    """
    Not a strict guarantee, but with genre words boosted in the tag soup,
    the top match should usually share at least one genre with the seed.
    Checking on a handful of samples rather than asserting on just one,
    since any single comparison could be a fluke.
    """
    sample = catalog.sample(10, random_state=1)
    genre_overlap_count = 0
    for _, row in sample.iterrows():
        seed_genres = set(row["genres"].split("|"))
        top_match = content_model.similar_titles(row["title"], top_n=1)
        if top_match.empty:
            continue
        match_genres = set(top_match.iloc[0]["genres"].split("|"))
        if seed_genres & match_genres:
            genre_overlap_count += 1
    assert genre_overlap_count >= 6  # at least 6/10 should share a genre


def test_series_span_multiple_platforms(catalog):
    """
    Making sure the series catalog is actually pulling from more than
    just one streaming platform - this would catch someone accidentally
    reverting data_prep.py back to the Netflix-only version.
    """
    series = catalog[catalog["type"] == "series"]
    platforms_present = set(series["platform"].dropna().unique())
    assert len(platforms_present) >= 3
    assert {"Netflix", "Amazon Prime", "Disney+"}.issubset(platforms_present)


def test_hybrid_trending_not_empty(hybrid_model):
    result = hybrid_model.trending(top_n=10)
    assert len(result) == 10


def test_hybrid_recommend_for_new_user(hybrid_model):
    result = hybrid_model.recommend_for_new_user(["Action", "Comedy"], top_n=5)
    assert len(result) <= 5
    assert not result.empty


def test_hybrid_recommend_for_known_user(hybrid_model, ratings):
    some_user = ratings["user_id"].iloc[0]
    result = hybrid_model.recommend_for_known_user(some_user, top_n=5)
    assert not result.empty


def test_hybrid_recommend_for_unknown_user_falls_back_to_trending(hybrid_model):
    result = hybrid_model.recommend(user_id=999999999, top_n=5)
    # should NOT be empty - unknown user with no genre hints should get trending
    assert not result.empty
