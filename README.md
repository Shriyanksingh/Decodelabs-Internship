# Movie & Web Series Recommender

This is Project 3 (AI Recommendation Logic) from the DecodeLabs kit,
built out as an actual hybrid recommender instead of the basic "match
tags with cosine similarity" script the brief describes. It still uses
that same core idea (TF-IDF + cosine similarity), but pairs it with a
collaborative filtering model trained on **real user ratings**, plus
proper cold-start handling, offline evaluation, a CLI, and a small web
app on top.

## The data - all real, nothing simulated

Four real public datasets get combined here. Raw files are in
`data/raw/` exactly as downloaded; `src/data_prep.py` does all the
cleaning/joining and writes out the final `data/movies_catalog.csv`
and `data/ratings.csv` that the rest of the project runs on.

| Dataset | What it provides | Size |
|---|---|---|
| **TMDB 5000 Movies + Credits** (The Movie Database, via Kaggle) | Real movie metadata: genres, cast, director, plot overview, vote average, vote count, popularity | 4,799 movies (after cleaning) |
| **MovieLens `ml-latest-small`** (GroupLens Research, University of Minnesota) | Real ratings from real anonymized users, plus `links.csv` which maps MovieLens IDs to TMDB IDs | 671 users, ~100k ratings, ~67k of which map cleanly onto our TMDB movie catalog |
| **Netflix / Amazon Prime / Disney+ title catalogs** (Kaggle-style scrapes, three separate datasets) | Real TV/web series metadata - cast, director, genre, description - across three streaming platforms instead of just one | 4,587 series total (2,410 Netflix + 1,787 Amazon Prime + 390 Disney+, deduplicated by title) |
| **IMDb TV series scrape** | Real IMDb rating + vote count + genre + plot for a large sample of well-known TV series, joined onto the streaming catalog by title | ~1,974 series, of which 328 matched a title in the combined streaming catalog |

Final combined catalog: **9,386 real titles** (4,799 movies + 4,587
series spanning three platforms), with **66,941 real ratings** from
**671 real MovieLens users**, and **328 series enriched with genuine
IMDb rating/vote data**.

**Two honest limitations worth calling out**:

1. MovieLens only rates movies, not TV shows, so the collaborative
   filtering signal only exists for the movie half of the catalog.
   Series recommendations run on content-based similarity
   (genres/cast/director/description) instead.
2. The IMDb-to-streaming-catalog join is a simple exact title match, so
   it only successfully enriches ~330 of the ~4,600 series with real
   popularity numbers. The rest fall back to a recency-based ranking
   when nothing else is available. A production system would join on a
   stable ID (IMDb tt-number, TMDB id) instead of title text - this is
   a deliberate simplification, documented here rather than hidden.

Neither of these is a corner cut for convenience - they're the real
shape of the data, and handling that kind of source-to-source asymmetry
honestly is part of what a real hybrid recommender has to do. Both are
called out again inline in `hybrid.py`.

If you'd rather point this at a different/larger dataset later,
`data_prep.py` is the only file that needs to change - everything
downstream just expects `movie_id, title, type, genres, director, cast,
overview, vote_average, vote_count` columns in the catalog and
`user_id, movie_id, rating` in the ratings file.

## How the recommender actually works

**Content-based side** (`content_based.py`)
Every title gets turned into a "tag soup" - genres (repeated for extra
weight), director, cast, and plot overview/description all squashed into
one blob of text. TF-IDF turns that into vectors, cosine similarity
finds what's close to what.

**Collaborative side** (`collaborative.py`)
Builds a real user x movie ratings matrix from the MovieLens data,
mean-centers it (a "harsh" rater's 3 stars and a "generous" rater's 4.5
stars can mean the same thing), and runs SVD to find latent factors.
From there it predicts how a user would probably rate anything they
haven't seen yet.

**Hybrid layer** (`hybrid.py`)
Blends both signals (normalized to the same 0-1 scale first), and
handles the classic "cold start" problem:
- brand new user + told us favorite genres → content-based only, seeded
  from the most popular/recent titles in those genres
- brand new user + no info at all → trending fallback (real popularity
  for movies, recency for series)

**Evaluation** (`evaluation.py`)
Holds out a slice of each real user's genuinely-liked movies (4+ stars),
checks whether the recommender surfaces them back in a top-k list, and
reports precision@k / recall@k / catalog coverage.

## Running it

```bash
pip install -r requirements.txt

# rebuild the catalog + ratings from the raw real datasets 
cd src && python data_prep.py && cd ..

# CLI
python -m src.cli trending --top_n 10
python -m src.cli similar --title "Inception" --top_n 10
python -m src.cli user --user_id 1 --top_n 10
python -m src.cli new --genres Action Comedy --top_n 10

# web app
python app/app.py
# then open http://127.0.0.1:5001

# tests
pytest tests/ -v
```

## Folder layout

```
project3/
├── data/
│   ├── raw/                       the original downloaded files, untouched:
│   │   ├── tmdb_5000_movies.csv
│   │   ├── tmdb_5000_credits.csv
│   │   ├── ml_movies.csv / ml_ratings.csv / ml_links.csv
│   │   ├── netflix_titles.csv
│   │   ├── amazon_prime_titles.csv
│   │   ├── disney_plus_titles.csv
│   │   └── tv_shows_multi_platform.csv    (IMDb TV series scrape)
│   ├── movies_catalog.csv          cleaned + merged: 4,799 real movies + 4,587 real series
│   ├── ratings.csv                  66,941 real ratings from 671 real users
│   └── users.csv                     the 671 real MovieLens user ids
├── src/
│   ├── config.py                   paths + constants
│   ├── data_prep.py                 cleans + joins all four raw datasets above
│   ├── content_based.py              TF-IDF + cosine similarity engine
│   ├── collaborative.py               SVD-based collaborative filtering
│   ├── hybrid.py                       blends both + cold-start handling
│   ├── evaluation.py                    precision@k / recall@k / coverage
│   └── cli.py                            command line interface
├── app/
│   ├── app.py                     Flask app
│   └── templates/index.html
├── tests/test_recommender.py
└── requirements.txt
```

## A note on the evaluation numbers

Precision@k / recall@k on a real 671-user, ~100k-rating dataset spread
across a much larger (7,209-item) combined catalog will look modest
compared to a paper reporting numbers tuned specifically for the
MovieLens benchmark - that's expected here since only about half the
catalog (the movie half) has any rating signal at all, and the
weighting between content/collaborative scores is a simple default
rather than something tuned against a validation set. Treat the
evaluation code as a working template for measuring recommender quality
properly, not as a claim that these particular numbers are optimal.
