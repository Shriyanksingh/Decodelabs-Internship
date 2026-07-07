"""
cli.py

Quick interactive terminal tool for poking at the recommender without
needing to spin up the web app. Three modes:

  python -m src.cli similar --title "Wild Fracture"
  python -m src.cli user --user_id 12
  python -m src.cli new --genres Action Comedy
"""

import argparse
import pandas as pd

from . import config
from .hybrid import HybridRecommender


def load_data():
    catalog = pd.read_csv(config.CATALOG_PATH)
    ratings = pd.read_csv(config.RATINGS_PATH)
    return catalog, ratings


def main():
    parser = argparse.ArgumentParser(description="movie / web series recommender - CLI")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_similar = sub.add_parser("similar", help="find titles similar to one you already like")
    p_similar.add_argument("--title", required=True)
    p_similar.add_argument("--top_n", type=int, default=10)

    p_user = sub.add_parser("user", help="get personalized recs for an existing user id")
    p_user.add_argument("--user_id", type=int, required=True)
    p_user.add_argument("--top_n", type=int, default=10)

    p_new = sub.add_parser("new", help="get recs for a brand new user based on favorite genres")
    p_new.add_argument("--genres", nargs="+", required=True)
    p_new.add_argument("--top_n", type=int, default=10)

    p_trending = sub.add_parser("trending", help="just show what's popular right now")
    p_trending.add_argument("--top_n", type=int, default=10)

    args = parser.parse_args()

    catalog, ratings = load_data()
    print("loading models (TF-IDF + SVD, might take a second)...")
    engine = HybridRecommender(catalog, ratings)

    if args.mode == "similar":
        result = engine.content_model.similar_titles(args.title, top_n=args.top_n)
    elif args.mode == "user":
        result = engine.recommend_for_known_user(args.user_id, top_n=args.top_n)
    elif args.mode == "new":
        result = engine.recommend_for_new_user(args.genres, top_n=args.top_n)
    elif args.mode == "trending":
        result = engine.trending(top_n=args.top_n)
    else:
        result = pd.DataFrame()

    if result.empty:
        print("no recommendations found - double check the title/user_id you passed in")
    else:
        print(result.to_string(index=False))


if __name__ == "__main__":
    main()
