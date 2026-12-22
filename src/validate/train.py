from pathlib import Path

import os
import sys

root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(root))
os.chdir(root)

from scipy.stats import pearsonr, spearmanr

from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import SVR

from src.validate.model import CalibratedPerStyleModel, STYLES, apply_linear_calibrators

import pandas as pd
import numpy as np

import warnings
import joblib
import json

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message=".*valid feature names.*")
warnings.filterwarnings("ignore", message=".*feature names.*")

N_BOOT = 2000
RNG = np.random.default_rng(42)

WEIGHT_ALPHA = {s: 0.0 for s in STYLES}
USE_CALIBRATION = True

DISPLAY_NAMES = {
    "mae": "MAE",
    "rmse": "RMSE",
    "mae_over_std": "MAE/σ",
    "r2": "R²",
    "pearson": "Pearson r",
    "spearman": "Spearman ρ",
    "ccc": "CCC",
    "bias": "Bias",
    "calib_slope": "Calib. slope",
    "skill_vs_mean": "Skill vs μ",
    "skill_vs_median": "Skill vs med",
    "target_mean": "Target μ",
    "target_std": "Target σ",
}

DISPLAY_ORDER = [
    "mae", "rmse", "mae_over_std",
    "r2", "pearson", "spearman", "ccc",
    "bias", "calib_slope",
    "skill_vs_mean", "skill_vs_median",
    "target_mean", "target_std",
]

def format(df):
    out = df.copy()
    
    for col in out.columns:
        col_name = col[-1] if isinstance(col, tuple) else col
        
        if not np.issubdtype(out[col].dtype, np.number):
            continue
            
        signed = str(col_name).startswith("Δ") or str(col_name).startswith("+")
        
        if signed:
            out[col] = out[col].apply(lambda v: f"{v:+.3f}" if pd.notna(v) else "")
            
        else:
            out[col] = out[col].apply(lambda v: f"{v:.3f}" if pd.notna(v) else "")
            
    return out


def create(metrics, cols=None, add_mean=True):
    if cols is None:
        cols = DISPLAY_ORDER

    df = pd.DataFrame(metrics).T[cols].astype(float)
    df = df.rename(columns=DISPLAY_NAMES)

    if add_mean:
        df.loc["— mean —"] = df.mean()

    return df


def print_metrics(title, metrics, dom=None):
    print(f"\n{title}")

    print(format(create(metrics)).to_string())

    if dom is not None:
        print()

        cm = pd.DataFrame(
            dom["confusion_matrix"],
            index=[f"true:{s}" for s in STYLES],
            columns=[f"pred:{s}" for s in STYLES],
        )

        cm["support"] = cm.sum(axis=1)

        print(cm.to_string())
        print()
        print(f"accuracy: {dom['accuracy'] * 100:.1f}% top-2: {dom['top2_accuracy'] * 100:.1f}%")


def print_calibration_comparison(title, raw, cal):
    print(f"\n{title}: raw -> calibrated")

    metric_order = [("mae", "MAE"), ("pearson", "r"), ("r2", "R²")]

    data = {}

    for m, label in metric_order:
        r_vals = [raw[s][m] for s in STYLES]
        c_vals = [cal[s][m] for s in STYLES]

        data[(label, "raw")] = r_vals + [float(np.mean(r_vals))]
        data[(label, "cal")] = c_vals + [float(np.mean(c_vals))]

        data[(label, "Δ")] = [c - r for c, r in zip(c_vals, r_vals)] + [float(np.mean(c_vals) - np.mean(r_vals))]

    df = pd.DataFrame(data, index=STYLES + ["- mean -"])

    if not isinstance(df.columns, pd.MultiIndex):
        df.columns = pd.MultiIndex.from_tuples(df.columns.tolist())

    print(format(df).to_string())


def print_calibration_params(cals):
    print("\nCalibration parameters (y_cal = a·y_raw + b)")

    rows = [{"style": s, "slope a": cals[s][0], "+intercept b": cals[s][1]} for s in STYLES]

    print(format(pd.DataFrame(rows).set_index("style")).to_string())


def print_svr_params(models):
    print("\nSVR best params (full-data models)")

    rows = [{"style": s, **models[s].named_steps["svr"].best_params_} for s in STYLES]

    print(pd.DataFrame(rows).set_index("style").to_string())


def print_bootstrap_ci(ci):
    print("\nBootstrap 95% CI (holdout, calibrated)")

    for s in STYLES:
        (m_lo, m_hi) = ci[s]["mae_ci"]
        (r_lo, r_hi) = ci[s]["r_ci"]

        print(f"{s:12s}  MAE [{m_lo:6.3f}, {m_hi:6.3f}]   r [{r_lo:6.3f}, {r_hi:6.3f}]")


def print_summary(test_metrics_cal, test_dom_cal, oof_metrics_cal):
    def _mean(metrics, key):
        return float(np.mean([metrics[s][key] for s in STYLES]))

    maes = {s: test_metrics_cal[s]["mae"] for s in STYLES}
    best, worst = min(maes, key=maes.get), max(maes, key=maes.get)

    print("\nSUMMARY")

    print(f"OOF  (train): MAE {_mean(oof_metrics_cal, 'mae'):.3f} Pearson r {_mean(oof_metrics_cal, 'pearson'):.3f}")
    print(f"Hold (test):  MAE {_mean(test_metrics_cal, 'mae'):.3f} Pearson r {_mean(test_metrics_cal, 'pearson'):.3f} R² {_mean(test_metrics_cal, 'r2'):.3f} CCC {_mean(test_metrics_cal, 'ccc'):.3f}")
    print(f"Skill vs mean baseline: {_mean(test_metrics_cal, 'skill_vs_mean') * 100:.1f}%")
    print(f"Dominant style: accuracy {test_dom_cal['accuracy'] * 100:.1f}% top-2 {test_dom_cal['top2_accuracy'] * 100:.1f}%")

    print(f"Best style  (lowest MAE):  {best:12s} {maes[best]:.3f}")
    print(f"Worst style (highest MAE): {worst:12s} {maes[worst]:.3f}")


def make_style_model():
    return Pipeline([
        ("norm", Normalizer(norm="l2")),
        ("center", StandardScaler(with_std=False)),
        ("svr", GridSearchCV(
            SVR(kernel="rbf"),
            param_grid={
                "C": [0.5, 1.5, 5.0],
                "epsilon": [0.005, 0.02, 0.05],
                "gamma": ["scale", 0.5],
            },
            cv=3,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )),
    ])


def value_weights(y, alpha, bins=(0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0)):
    if alpha <= 0:
        return None

    w = np.ones(len(y), dtype=float)

    n_bins = len(bins) - 1
    target = len(y) / n_bins

    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (y >= lo) & (y <= hi) if lo == 0.0 else (y > lo) & (y <= hi)

        n = int(mask.sum())

        if n > 0:
            w[mask] = (target / n) ** alpha

    return w / w.mean()


def fit_style_model(X_tr, y_tr, sw=None):
    model = make_style_model()

    if sw is not None:
        try:
            model.fit(X_tr, y_tr, svr__sample_weight=sw)

            return model

        except TypeError:
            pass

    model = make_style_model()

    model.fit(X_tr, y_tr)

    return model


def fit_linear_calibrators(p_oof, y_true):
    cals = {}

    for j, s in enumerate(STYLES):

        a, b = np.polyfit(p_oof[:, j], y_true[:, j], 1)

        if not np.isfinite(a) or a <= 0.2 or a > 5.0:
            a, b = 1.0, 0.0

        cals[s] = (float(a), float(b))

    return cals


def predict(model, X):
    return np.clip(model.predict(X), 0.0, 1.0)


def safe_corr(fn, a, b):
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return float("nan")

    return float(fn(a, b)[0])


def ccc(y, p):
    cov = ((y - y.mean()) * (p - p.mean())).mean()

    denom = y.var() + p.var() + (y.mean() - p.mean()) ** 2

    return float(2 * cov / denom) if denom > 0 else float("nan")


def style_metrics(y, p, base_mean, base_median):
    mae = mean_absolute_error(y, p)

    mae_mean = mean_absolute_error(y, base_mean)
    mae_med = mean_absolute_error(y, base_median)

    std = y.std()

    slope = np.polyfit(p, y, 1)[0] if np.std(p) > 1e-12 else float("nan")

    return {
        "mae": float(mae),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "r2": float(r2_score(y, p)),
        "pearson": safe_corr(pearsonr, y, p),
        "spearman": safe_corr(spearmanr, y, p),
        "ccc": ccc(y, p),
        "bias": float((p - y).mean()),
        "mae_over_std": float(mae / std) if std > 0 else float("nan"),
        "mae_baseline_mean": float(mae_mean),
        "mae_baseline_median": float(mae_med),
        "skill_vs_mean": float(1 - mae / mae_mean) if mae_mean > 0 else float("nan"),
        "skill_vs_median": float(1 - mae / mae_med) if mae_med > 0 else float("nan"),
        "calib_slope": float(slope),
        "target_mean": float(y.mean()),
        "target_std": float(std),
    }


def evaluate(Y, P, base_mean, base_median):
    return {s: style_metrics(Y[:, j], P[:, j], base_mean[:, j], base_median[:, j]) for j, s in enumerate(STYLES)}


def dominant_report(Y, P):
    y_dom, p_dom = Y.argmax(axis=1), P.argmax(axis=1)

    top2 = np.argsort(-P, axis=1)[:, :2]

    return {
        "accuracy": float((y_dom == p_dom).mean()),
        "top2_accuracy": float(np.mean([y_dom[i] in top2[i] for i in range(len(y_dom))])),
        "confusion_matrix": confusion_matrix(y_dom, p_dom, labels=range(len(STYLES))).tolist(),
    }


def bootstrap_ci(y, p):
    maes, rs = [], []

    for _ in range(N_BOOT):
        idx = RNG.integers(0, len(y), len(y))

        maes.append(mean_absolute_error(y[idx], p[idx]))

        r = safe_corr(pearsonr, y[idx], p[idx])

        if not np.isnan(r):
            rs.append(r)

    return {
        "mae_ci": np.percentile(maes, [2.5, 97.5]).tolist(),
        "r_ci": np.percentile(rs, [2.5, 97.5]).tolist() if rs else [float("nan")] * 2
    }


df = pd.read_csv("data/styles/styles.csv", encoding="utf-8")

X = np.load("data/styles/styles.npy")
Y = df[STYLES].values.astype(float)

assert len(df) == len(X), f"df={len(df)}, X={len(X)}"

dominant = Y.argmax(axis=1)

X_train, X_test, Y_train, Y_test, dom_train, _ = train_test_split(
    X, Y, dominant, test_size=0.2, random_state=42, stratify=dominant
)

weights_train = {s: value_weights(Y_train[:, j], WEIGHT_ALPHA[s]) for j, s in enumerate(STYLES)}

oof_preds = np.zeros_like(Y_train)
oof_mean = np.zeros_like(Y_train)
oof_median = np.zeros_like(Y_train)

splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X_train, dom_train))

for tr, va in splits:
    for j, s in enumerate(STYLES):
        sw = weights_train[s][tr] if weights_train[s] is not None else None
        model = fit_style_model(X_train[tr], Y_train[tr, j], sw=sw)

        oof_preds[va, j] = np.clip(model.predict(X_train[va]), 0.0, 1.0)

    oof_mean[va] = Y_train[tr].mean(axis=0)
    oof_median[va] = np.median(Y_train[tr], axis=0)

cals = fit_linear_calibrators(oof_preds, Y_train) if USE_CALIBRATION else {}
oof_preds_cal = apply_linear_calibrators(oof_preds, cals) if USE_CALIBRATION else oof_preds

test_preds = np.zeros_like(Y_test)

for j, s in enumerate(STYLES):
    model = fit_style_model(X_train, Y_train[:, j], sw=weights_train[s])

    test_preds[:, j] = np.clip(model.predict(X_test), 0.0, 1.0)

test_preds_cal = apply_linear_calibrators(test_preds, cals) if USE_CALIBRATION else test_preds

weights_full = {s: value_weights(Y[:, j], WEIGHT_ALPHA[s]) for j, s in enumerate(STYLES)}
final_models = {s: fit_style_model(X, Y[:, j], sw=weights_full[s]) for j, s in enumerate(STYLES)}

final = CalibratedPerStyleModel(final_models, cals, use_calibration=USE_CALIBRATION)

base_mean_test = np.tile(Y_train.mean(axis=0), (len(Y_test), 1))
base_median_test = np.tile(np.median(Y_train, axis=0), (len(Y_test), 1))

oof_metrics = evaluate(Y_train, oof_preds, oof_mean, oof_median)
oof_metrics_cal = evaluate(Y_train, oof_preds_cal, oof_mean, oof_median)

test_metrics = evaluate(Y_test, test_preds, base_mean_test, base_median_test)
test_metrics_cal = evaluate(Y_test, test_preds_cal, base_mean_test, base_median_test)

oof_dom = dominant_report(Y_train, oof_preds)
oof_dom_cal = dominant_report(Y_train, oof_preds_cal)

test_dom = dominant_report(Y_test, test_preds)
test_dom_cal = dominant_report(Y_test, test_preds_cal)

print_metrics("OUT-OF-FOLD (TRAIN) - RAW", oof_metrics, oof_dom)
print_metrics("OUT-OF-FOLD (TRAIN) - CALIBRATED", oof_metrics_cal, oof_dom_cal)
print_metrics("HOLDOUT (TEST) - RAW", test_metrics, test_dom)
print_metrics("HOLDOUT (TEST) - CALIBRATED", test_metrics_cal, test_dom_cal)

if USE_CALIBRATION:
    print_calibration_comparison("OUT-OF-FOLD", oof_metrics, oof_metrics_cal)
    print_calibration_comparison("HOLDOUT", test_metrics, test_metrics_cal)
    print_calibration_params(cals)

print_svr_params(final_models)

ci = {s: bootstrap_ci(Y_test[:, j], test_preds_cal[:, j]) for j, s in enumerate(STYLES)}
print_bootstrap_ci(ci)

print_summary(test_metrics_cal, test_dom_cal, oof_metrics_cal)

joblib.dump(final, "artifacts/pipeline.joblib")


def pick(metrics, key):
    return {s: metrics[s][key] for s in STYLES}


with open("artifacts/metadata.json", "w", encoding="utf-8") as f:
    json.dump({
        "n_samples_total": len(df),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "styles": STYLES,
        "model": "per-style Normalizer(l2) + centering + SVR(rbf) + linear calibration",
        "weight_alpha": WEIGHT_ALPHA,
        "use_calibration": USE_CALIBRATION,
        "svr_best_params": {
            s: final_models[s].named_steps["svr"].best_params_ for s in STYLES
        },
        "calibration_params": {
            s: {"slope": cals[s][0], "intercept": cals[s][1]} for s in STYLES
        } if USE_CALIBRATION else {},
        "holdout_mae": pick(test_metrics_cal, "mae"),
        "holdout_r": pick(test_metrics_cal, "pearson"),
        "holdout_r2": pick(test_metrics_cal, "r2"),
        "holdout_ccc": pick(test_metrics_cal, "ccc"),
        "holdout_skill_vs_mean": pick(test_metrics_cal, "skill_vs_mean"),
        "holdout_bias": pick(test_metrics_cal, "bias"),
        "holdout_bootstrap_ci": ci,
        "holdout_dominant": test_dom_cal,
        "oof_mae": pick(oof_metrics_cal, "mae"),
        "oof_r": pick(oof_metrics_cal, "pearson"),
        "oof_r2": pick(oof_metrics_cal, "r2"),
        "oof_skill_vs_mean": pick(oof_metrics_cal, "skill_vs_mean"),
        "oof_dominant": oof_dom_cal,
        "full_metrics": {
            "oof_raw": oof_metrics,
            "oof_calibrated": oof_metrics_cal,
            "test_raw": test_metrics,
            "test_calibrated": test_metrics_cal,
        },
    }, f, ensure_ascii=False, indent=2)
