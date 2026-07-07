"""
just the file paths and a few constants used across the project.
kept it in one place so nobody has to go hunting for magic strings.
"""
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

CATALOG_PATH = os.path.join(DATA_DIR, "movies_catalog.csv")
USERS_PATH = os.path.join(DATA_DIR, "users.csv")
RATINGS_PATH = os.path.join(DATA_DIR, "ratings.csv")

RANDOM_STATE = 7

# how many latent factors to use in the collaborative filtering SVD
SVD_FACTORS = 40

# default weighting between content-based and collaborative scores in
# the hybrid recommender (content_weight + collab_weight should be 1).
# leaning a bit more on content here - in quick offline testing on our
# synthetic ratings it held up a bit better than a straight 50/50 split,
# but this is exactly the kind of thing you'd A/B test with real users
DEFAULT_CONTENT_WEIGHT = 0.6
DEFAULT_COLLAB_WEIGHT = 0.4
