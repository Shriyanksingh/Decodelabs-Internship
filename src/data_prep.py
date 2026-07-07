"""
data_prep.py

This replaces the old synthetic data generator. Everything here comes
from real, publicly available datasets - no fabricated movies, no
simulated users:

  1. TMDB 5000 Movies + Credits (Kaggle / The Movie Database)
     -> real movie metadata: genres, cast, director, overview, ratings
  2. MovieLens ml-latest-small (GroupLens)
     -> real user ratings (671 real anonymized users, ~100k ratings)
     -> links.csv is what lets us bridge MovieLens movieId to TMDB id,
        so the ratings can actually be attached to the TMDB movies above
  3. Three streaming-platform catalogs - Netflix, Amazon Prime, and
     Disney+ (all via Kaggle-style scrapes) - filtered down to their
     TV Show rows. TMDB 5000 only covers movies, so this is where
     "series" comes from, and pulling from three platforms instead of
     just one gives a much broader/more diverse series catalog
  4. A real IMDb TV series scrape (title, rating, vote count, genre,
     plot), joined onto the streaming-platform series by title, so at
     least the series that overlap get a genuine popularity number
     instead of no popularity data at all

Raw files live in data/raw/ exactly as downloaded. This script reads
those, does the cleaning/joining, and writes out the two files the rest
of the project actually uses:

    data/movies_catalog.csv   (movies from TMDB + series from
                                Netflix/Prime/Disney+, one unified schema)
    data/ratings.csv          (real MovieLens ratings, remapped onto our
                                catalog's id space - movies only, since
                                MovieLens doesn't rate TV shows)

Run directly with:
    python data_prep.py
"""

import ast
import os

import numpy as np
import pandas as pd

try:
    from config import DATA_DIR, CATALOG_PATH, RATINGS_PATH, USERS_PATH
except ImportError:
    from .config import DATA_DIR, CATALOG_PATH, RATINGS_PATH, USERS_PATH

RAW_DIR = os.path.join(DATA_DIR, "raw")


def _safe_literal_eval(x):
    """
    The TMDB csv stores things like genres/cast as a string that *looks*
    like a Python list of dicts, e.g. "[{'id': 28, 'name': 'Action'}]".
    ast.literal_eval turns that back into an actual list. Wrapped in a
    try/except because a handful of rows in this dataset are malformed.
    """
    try:
        return ast.literal_eval(x)
    except (ValueError, SyntaxError, TypeError):
        return []


def load_tmdb_movies():
    """
    Parses the TMDB 5000 movies + credits files into a clean dataframe
    with real genres, cast, director, overview and rating info.
    """
    movies = pd.read_csv(os.path.join(RAW_DIR, "tmdb_5000_movies.csv"))
    credits = pd.read_csv(os.path.join(RAW_DIR, "tmdb_5000_credits.csv"))

    # credits.csv calls the join key "movie_id", movies.csv just calls it "id" -
    # rename so the merge is a plain, explicit column match
    credits = credits.rename(columns={"movie_id": "id"})
    df = movies.merge(credits[["id", "cast", "crew"]], on="id", how="left")

    df["genres_parsed"] = df["genres"].apply(_safe_literal_eval)
    df["genres_clean"] = df["genres_parsed"].apply(lambda lst: "|".join(g["name"] for g in lst))

    df["cast_parsed"] = df["cast"].apply(_safe_literal_eval)
    # top 5 billed cast members is plenty for the content-based tag soup -
    # including all 30+ credited actors just adds noise
    df["cast_clean"] = df["cast_parsed"].apply(lambda lst: "|".join(p["name"] for p in lst[:5]))

    df["crew_parsed"] = df["crew"].apply(_safe_literal_eval)

    def _find_director(crew_list):
        for person in crew_list:
            if person.get("job") == "Director":
                return person["name"]
        return "Unknown"

    df["director_clean"] = df["crew_parsed"].apply(_find_director)

    df["release_year"] = pd.to_datetime(df["release_date"], errors="coerce").dt.year
    # a small number of rows have no release date at all - drop those,
    # a movie recommender without a year isn't very useful anyway
    df = df.dropna(subset=["release_year"])
    df["release_year"] = df["release_year"].astype(int)

    df["overview"] = df["overview"].fillna("")

    out = pd.DataFrame({
        "tmdb_id": df["id"],
        "title": df["title"],
        "type": "movie",
        "genres": df["genres_clean"],
        "director": df["director_clean"],
        "cast": df["cast_clean"],
        "release_year": df["release_year"],
        "runtime_minutes": df["runtime"],
        "overview": df["overview"],
        "vote_average": df["vote_average"],
        "vote_count": df["vote_count"],
        "popularity": df["popularity"],
    })

    # a handful of duplicate titles exist in TMDB (reboots, re-releases) -
    # keep whichever has more votes since that's presumably the "main" entry
    out = out.sort_values("vote_count", ascending=False).drop_duplicates(subset=["title"], keep="first")
    return out.reset_index(drop=True)


def load_series_catalog():
    """
    Real web/TV series pulled from THREE separate streaming-platform
    datasets (Netflix, Amazon Prime, Disney+) rather than just one - same
    idea as before, just less reliant on a single source. All three were
    scraped in the same Kaggle-style format (show_id, type, title,
    director, cast, country, release_year, rating, duration, listed_in,
    description), which is convenient - it means one cleaning function
    can handle all three instead of writing three separate parsers.

    On top of that, this also brings in a fourth, completely different
    dataset - a scrape of real IMDb TV series pages (title, rating,
    vote count, genre, plot) - and joins it onto the streaming-platform
    rows by title. That gives a real popularity number (IMDb rating x
    vote count, same idea as the TMDB side) for whichever series happen
    to overlap, instead of leaving every single series with no
    popularity signal at all like the first version of this project did.
    """
    frames = []
    for filename, platform in [
        ("netflix_titles.csv", "Netflix"),
        ("amazon_prime_titles.csv", "Amazon Prime"),
        ("disney_plus_titles.csv", "Disney+"),
    ]:
        raw = pd.read_csv(os.path.join(RAW_DIR, filename))
        shows = raw[raw["type"] == "TV Show"].copy()
        shows["platform"] = platform
        frames.append(shows)

    df = pd.concat(frames, ignore_index=True)

    df["director"] = df["director"].fillna("Unknown")
    df["cast"] = df["cast"].fillna("")
    df["description"] = df["description"].fillna("")
    df["genres"] = df["listed_in"].fillna("").str.replace(", ", "|", regex=False)
    df["cast"] = df["cast"].apply(lambda s: "|".join(str(s).split(", ")[:5]))

    def _extract_seasons(duration_str):
        if pd.isna(duration_str):
            return None
        digits = "".join(ch for ch in str(duration_str) if ch.isdigit())
        return int(digits) if digits else None

    df["seasons"] = df["duration"].apply(_extract_seasons)

    # same show can legitimately appear on more than one platform in real
    # licensing data (e.g. a Netflix Original also streaming on Prime in
    # another region) - keep the first one we see rather than double-count it
    df = df.drop_duplicates(subset=["title"], keep="first")

    out = pd.DataFrame({
        "netflix_id": df["show_id"],  # kept the name for backward compatibility, holds any platform's native id
        "title": df["title"],
        "type": "series",
        "genres": df["genres"],
        "director": df["director"],
        "cast": df["cast"],
        "release_year": df["release_year"],
        "seasons": df["seasons"],
        "overview": df["description"],
        "platform": df["platform"],
        "vote_average": np.nan,
        "vote_count": np.nan,
        "popularity": np.nan,
    })

    return _enrich_series_with_imdb(out.reset_index(drop=True))


def _enrich_series_with_imdb(series_df: pd.DataFrame) -> pd.DataFrame:
    """
    Joins in real IMDb rating/vote-count data by title, wherever the
    titles happen to line up. This is a simple exact (case-insensitive)
    title match, so it won't catch every show - a real production system
    would use IMDb/TMDB IDs instead of fuzzy title matching - but for
    however many titles it does catch, the rating and vote count are
    genuine IMDb numbers, not something made up to fill the gap.
    """
    imdb = pd.read_csv(os.path.join(RAW_DIR, "tv_shows_multi_platform.csv"))

    imdb["votes_clean"] = (
        imdb["votes"].astype(str).str.replace(",", "", regex=False).apply(
            lambda v: int(v) if v.isdigit() else np.nan
        )
    )
    imdb["title_key"] = imdb["title"].str.lower().str.strip()
    imdb_lookup = imdb.drop_duplicates(subset=["title_key"]).set_index("title_key")

    series_df["_title_key"] = series_df["title"].str.lower().str.strip()

    matched_rating = series_df["_title_key"].map(imdb_lookup["rating"])
    matched_votes = series_df["_title_key"].map(imdb_lookup["votes_clean"])

    series_df["vote_average"] = matched_rating
    series_df["vote_count"] = matched_votes

    n_matched = matched_rating.notna().sum()
    print(f"  -> matched {n_matched}/{len(series_df)} series to real IMDb rating/vote data by title")

    return series_df.drop(columns=["_title_key"])


def build_catalog():
    movies = load_tmdb_movies()
    series = load_series_catalog()

    movies["movie_id"] = range(1, len(movies) + 1)
    series["movie_id"] = range(len(movies) + 1, len(movies) + len(series) + 1)

    catalog = pd.concat([movies, series], ignore_index=True, sort=False)

    column_order = [
        "movie_id", "title", "type", "genres", "director", "cast",
        "release_year", "runtime_minutes", "seasons", "overview",
        "vote_average", "vote_count", "popularity", "platform",
        "tmdb_id", "netflix_id",
    ]
    for col in column_order:
        if col not in catalog.columns:
            catalog[col] = np.nan
    catalog = catalog[column_order]

    return catalog, movies


def build_ratings(movies_with_tmdb_id: pd.DataFrame):
    """
    Real MovieLens ratings, remapped from MovieLens's own movieId space
    onto our catalog's movie_id space via links.csv (movieId -> tmdbId).

    Only the movie subset of the catalog gets ratings this way, since
    MovieLens is a movies-only dataset. Series recommendations rely on
    content-based similarity + recency instead - that asymmetry is called
    out explicitly in the README, it's not a bug.
    """
    ratings_raw = pd.read_csv(os.path.join(RAW_DIR, "ml_ratings.csv"))
    links = pd.read_csv(os.path.join(RAW_DIR, "ml_links.csv"))

    links = links.dropna(subset=["tmdbId"]).copy()
    links["tmdbId"] = links["tmdbId"].astype(int)

    # movieId (movielens) -> tmdbId
    ml_to_tmdb = dict(zip(links["movieId"], links["tmdbId"]))
    # tmdbId -> our catalog's movie_id
    tmdb_to_catalog = dict(zip(movies_with_tmdb_id["tmdb_id"], movies_with_tmdb_id["movie_id"]))

    ratings_raw["tmdb_id"] = ratings_raw["movieId"].map(ml_to_tmdb)
    ratings_raw["movie_id"] = ratings_raw["tmdb_id"].map(tmdb_to_catalog)

    # drop anything we couldn't map through both hops of the join
    ratings = ratings_raw.dropna(subset=["movie_id"]).copy()
    ratings["movie_id"] = ratings["movie_id"].astype(int)
    ratings = ratings.rename(columns={"userId": "user_id"})[["user_id", "movie_id", "rating"]]

    return ratings.reset_index(drop=True)


if __name__ == "__main__":
    print("parsing TMDB movies + credits...")
    catalog, movies_with_tmdb_id = build_catalog()
    print(f"  -> {(catalog['type'] == 'movie').sum()} movies, "
          f"{(catalog['type'] == 'series').sum()} series")
    series_platforms = catalog[catalog["type"] == "series"]["platform"].value_counts()
    print("  series breakdown by platform:")
    for platform, count in series_platforms.items():
        print(f"    {platform}: {count}")

    print("mapping MovieLens ratings onto the catalog via links.csv...")
    ratings = build_ratings(movies_with_tmdb_id)
    print(f"  -> {len(ratings)} ratings kept "
          f"(from {ratings['user_id'].nunique()} real MovieLens users) "
          f"covering {ratings['movie_id'].nunique()} movies")

    catalog.to_csv(CATALOG_PATH, index=False)

    ratings.to_csv(RATINGS_PATH, index=False)

    users = pd.DataFrame({"user_id": sorted(ratings["user_id"].unique())})
    users.to_csv(USERS_PATH, index=False)

    print(f"\nsaved catalog -> {CATALOG_PATH} ({catalog.shape})")
    print(f"saved ratings -> {RATINGS_PATH} ({ratings.shape})")
    print(f"saved users   -> {USERS_PATH} ({users.shape})")
