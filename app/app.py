"""
app.py

Small Flask front end so you can actually click around the recommender
instead of only using the CLI. Loads the catalog + ratings once at
startup (rebuilding the TF-IDF matrix and SVD every request would be
painfully slow), then just answers requests off the already-built model.
"""

import os
import sys

import pandas as pd
from flask import Flask, render_template, request, jsonify

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import config
from src.hybrid import HybridRecommender

app = Flask(__name__)

print("booting up the recommender (loading catalog + building models)...")
_catalog = pd.read_csv(config.CATALOG_PATH)
_ratings = pd.read_csv(config.RATINGS_PATH)
engine = HybridRecommender(_catalog, _ratings)
print("ready.")

ALL_GENRES = sorted({
    g for genre_str in _catalog["genres"].dropna()
    for g in genre_str.split("|") if g
})


@app.route("/")
def home():
    trending = engine.trending(top_n=12)
    return render_template("index.html", trending=trending.to_dict("records"), genres=ALL_GENRES)


@app.route("/search")
def search():
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify([])
    matches = _catalog[_catalog["title"].str.contains(query, case=False, na=False)]
    return jsonify(matches["title"].head(10).tolist())


@app.route("/similar")
def similar():
    title = request.args.get("title", "")
    if not title:
        return jsonify({"error": "missing title"}), 400
    result = engine.content_model.similar_titles(title, top_n=10)
    return jsonify(result.to_dict("records"))


@app.route("/for_user")
def for_user():
    try:
        user_id = int(request.args.get("user_id"))
    except (TypeError, ValueError):
        return jsonify({"error": "user_id must be an integer"}), 400
    result = engine.recommend_for_known_user(user_id, top_n=10)
    if result.empty:
        # not a real user in our dataset, so no ratings history to work with
        return jsonify({"error": "no ratings history found for that user_id"}), 404
    return jsonify(result.to_dict("records"))


@app.route("/for_new_user")
def for_new_user():
    genres = request.args.getlist("genre")
    if not genres:
        return jsonify({"error": "pick at least one genre"}), 400
    result = engine.recommend_for_new_user(genres, top_n=10)
    return jsonify(result.to_dict("records"))


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5001)
