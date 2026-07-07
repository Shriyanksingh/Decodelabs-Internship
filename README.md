# Project 2: AI Data Classification Pipeline

DecodeLabs Industrial Training Kit - Project 2 (Data Classification Using AI).

Takes the brief - "load a dataset, split it, apply a classification
algorithm" - and builds it into a small but proper ML pipeline instead
of a single throwaway script. Three classifiers get trained and compared
on **two real, public benchmark datasets**, so you can actually see which
approach works best and why, rather than trusting one accuracy number on
one dataset.

## Datasets - both real, nothing generated

| Dataset | Source | Samples | Classes | Features |
|---|---|---|---|---|
| **Iris** | Fisher, 1936 - the original classic benchmark | 150 | 3 (species) | 4 (sepal/petal length & width) |
| **Wine** | UCI Machine Learning Repository - chemical analysis of wines grown in the same region of Italy from 3 different cultivars | 178 | 3 (cultivar) | 13 (alcohol, flavanoids, proline, etc.) |

Both ship built into scikit-learn (`sklearn.datasets.load_iris` /
`load_wine`), so no internet download is required - `data_loader.py`
just writes them out to `data/iris.csv` and `data/wine.csv` the first
time you run anything, and reuses those files after that. Nothing here
is simulated or made up; these are two of the oldest, most-cited
benchmark datasets in the field.

## What's actually in here

- **Preprocessing** - missing value handling, feature scaling, a proper
  stratified 80/20 train/test split
- **Three models, each tuned with GridSearchCV**
  - K-Nearest Neighbors (with the classic "elbow curve" for picking K)
  - Logistic Regression
  - Random Forest
- **Real evaluation** - not just accuracy. Precision/recall/F1 (macro),
  confusion matrices, ROC-AUC, because on imbalanced data accuracy alone
  can be misleading
- **Plots** for everything - correlation heatmap, pairplot, PCA projection,
  KNN elbow curve, confusion matrices, ROC curves, and a leaderboard chart
  (all saved to `outputs/`)
- **A saved model** - whichever of the three does best on the held-out test
  set gets persisted to `models/best_model.joblib`
- A CLI (`predict_cli.py`) and a Flask app (`app/app.py`) to actually use
  the trained model

## How to run it

```bash
pip install -r requirements.txt

# trains all 3 models, tunes them, evaluates, saves the winner + plots
python -m src.train --dataset wine
# or
python -m src.train --dataset iris

# predict from the terminal (feature order must match data/<dataset>.csv,
# minus the target column)
python -m src.predict_cli --features "13.2,1.78,2.14,11.2,100,2.65,2.76,0.26,1.28,4.38,1.05,3.4,1050"

# or start the web app
python app/app.py
# then go to http://127.0.0.1:5000
```

## Folder layout

```
project2/
├── data/                    iris.csv + wine.csv (generated from sklearn on first run)
├── src/
│   ├── config.py            paths + constants
│   ├── data_loader.py         loads the real Iris/Wine datasets from sklearn
│   ├── preprocessing.py        scaling + stratified split
│   ├── models.py                the 3 models + their param grids
│   ├── train.py                  runs the whole pipeline end to end
│   ├── evaluate.py                metrics + confusion matrix + leaderboard
│   ├── visualize.py                all the plotting
│   └── predict_cli.py              command line predictions
├── app/
│   ├── app.py                    Flask API + simple form
│   └── templates/index.html
├── models/                      best_model.joblib lands here after training
├── outputs/                     generated plots + leaderboard.csv
├── tests/test_pipeline.py       pytest suite
└── requirements.txt
```

## Mapping back to the original brief

| Brief asked for | Where it lives |
|---|---|
| Load and understand a dataset | `data_loader.py` + `outputs/*_correlation_heatmap.png`, `*_pairplot.png` |
| Split into train/test | `preprocessing.py` -> `stratified_split()` |
| Apply a classification algorithm | KNN (with the elbow method, just like the deck), plus Logistic Regression and Random Forest for comparison |
| Data handling, supervised learning basics, model training | Covered throughout, on two real datasets, with cross-validation and hyperparameter tuning added on top |
