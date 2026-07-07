"""
evaluation.py

Quick way to sanity-check whether the recommender is actually doing
anything useful, using the classic precision@k / recall@k approach:

  - hide some of a user's real high ratings (the "test" set)
  - ask the recommender for their top-k picks
  - see how many of the hidden good ratings show up in that list

This isn't as rigorous as a proper offline eval with multiple folds,
but it's good enough to catch the recommender doing something obviously
broken (like just returning the same 10 movies for everyone).
"""

import random
import numpy as np
import pandas as pd

from .hybrid import HybridRecommender


def train_test_split_ratings(ratings_df: pd.DataFrame, holdout_fraction=0.2, min_ratings=10, seed=7):
    """
    For each user with enough ratings, hold out a fraction of their
    *positive* ratings (4+ stars - stuff they'd actually want recommended)
    to test against later.
    """
    rng = random.Random(seed)
    train_rows = []
    test_rows = []

    for user_id, group in ratings_df.groupby("user_id"):
        if len(group) < min_ratings:
            train_rows.append(group)
            continue

        positive = group[group["rating"] >= 4.0]
        if len(positive) < 3:
            train_rows.append(group)
            continue

        n_holdout = max(1, int(len(positive) * holdout_fraction))
        holdout_idx = rng.sample(list(positive.index), n_holdout)

        test_rows.append(group.loc[holdout_idx])
        train_rows.append(group.drop(index=holdout_idx))

    train_df = pd.concat(train_rows).reset_index(drop=True)
    test_df = pd.concat(test_rows).reset_index(drop=True) if test_rows else pd.DataFrame(columns=ratings_df.columns)
    return train_df, test_df


def precision_recall_at_k(recommender: HybridRecommender, catalog_df, test_df, k=10, sample_users=80):
    """
    Runs precision@k and recall@k averaged across a sample of users
    (checking every single user would take a while and the sample is
    plenty to get a reliable read).
    """
    users_with_holdout = test_df["user_id"].unique().tolist()
    if len(users_with_holdout) > sample_users:
        users_with_holdout = random.sample(users_with_holdout, sample_users)

    precisions = []
    recalls = []

    movie_id_lookup = catalog_df.set_index("title")["movie_id"].to_dict()

    for user_id in users_with_holdout:
        held_out_ids = set(test_df[test_df["user_id"] == user_id]["movie_id"])
        if not held_out_ids:
            continue

        recs = recommender.recommend_for_known_user(user_id, top_n=k)
        if recs.empty:
            continue

        recommended_ids = {movie_id_lookup.get(t) for t in recs["title"]}
        hits = held_out_ids & recommended_ids

        precisions.append(len(hits) / k)
        recalls.append(len(hits) / len(held_out_ids))

    return {
        "precision_at_k": round(float(np.mean(precisions)), 4) if precisions else 0.0,
        "recall_at_k": round(float(np.mean(recalls)), 4) if recalls else 0.0,
        "n_users_evaluated": len(precisions),
        "k": k,
    }


def catalog_coverage(recommender: HybridRecommender, catalog_df, sample_user_ids, k=10):
    """
    What fraction of the whole catalog ever shows up across a bunch of
    users' top-k lists? Low coverage usually means the system just keeps
    recommending the same popular handful of titles to everyone, which
    is a pretty common failure mode for naive popularity-heavy systems.
    """
    recommended_titles = set()
    for uid in sample_user_ids:
        recs = recommender.recommend_for_known_user(uid, top_n=k)
        recommended_titles.update(recs["title"].tolist())

    return round(len(recommended_titles) / len(catalog_df), 4)
