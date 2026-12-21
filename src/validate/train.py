from pathlib import Path

import sys
import os

root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root))
os.chdir(root)

from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scipy.stats import pearsonr

import pandas as pd
import numpy as np

import joblib
import json

STYLES = ["formal", "casual", "academic", "publicistic", "artistic"]

df = pd.read_csv("data/styles/styles.csv", encoding="utf-8")

X = np.load("data/styles/styles.npy")
Y = df[STYLES].values.astype(float)

print(df[STYLES].corr().round(2))
print()

dominant = Y.argmax(axis=1)

X_train, X_test, Y_train, Y_test, dom_train, dom_test = train_test_split(X, Y, dominant, test_size=0.2, random_state=42, stratify=dominant)

print(f"train: {len(X_train)}, test: {len(X_test)}")
print("dominate styles test:", np.bincount(dom_test))
print()

ALPHAS = np.logspace(-2, 4, 50)

kf = KFold(n_splits=5, shuffle=True, random_state=42)

pipe = Pipeline([("scaler", StandardScaler()), ("ridge", RidgeCV(alphas=ALPHAS, cv=None, alpha_per_target=True))])

oof_preds = cross_val_predict(pipe, X_train, Y_train, cv=kf)

print("Out-of-fold MAE (train, 5-fold):")

for j, style in enumerate(STYLES):
    mae = mean_absolute_error(Y_train[:, j], oof_preds[:, j])
    r = pearsonr(Y_train[:, j], oof_preds[:, j])[0]

    print(f"  {style:12s} MAE={mae:.3f}  r={r:.3f}")

print()

pipe.fit(X_train, Y_train)
test_preds = np.clip(pipe.predict(X_test), 0, 1)

print("Hold-out MAE (test, 20%):")

for j, style in enumerate(STYLES):
    mae = mean_absolute_error(Y_test[:, j], test_preds[:, j])
    r = pearsonr(Y_test[:, j], test_preds[:, j])[0]

    print(f"  {style:12s} MAE={mae:.3f}  r={r:.3f}")

print()

final = Pipeline([
    ("scaler", StandardScaler()),
    ("ridge", RidgeCV(alphas=ALPHAS, cv=None, alpha_per_target=True)),
])
final.fit(X, Y)

joblib.dump(final, "artifacts/pipeline.joblib")

with open("artifacts/metadata.json", "w", encoding="utf-8") as f:
    json.dump({
        "n_samples_total": len(df),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "styles": STYLES,
        "model": "RidgeCV + StandardScaler (alpha_per_target=True)",
        "encoder": "DeepPavlov/rubert-base-cased",
        "alphas_grid": "1e-2 .. 1e4, logspace 50",
        "alphas_chosen": {style: float(a) for style, a in zip(STYLES, np.atleast_1d(final.named_steps["ridge"].alpha_))},
        "data_file": "data/styles/styles.csv",
        "holdout_mae": {
            style: float(mean_absolute_error(Y_test[:, j], test_preds[:, j]))
            for j, style in enumerate(STYLES)
        },
        "holdout_r": {
            style: float(pearsonr(Y_test[:, j], test_preds[:, j])[0])
            for j, style in enumerate(STYLES)
        },
    }, f, ensure_ascii=False, indent=2)
