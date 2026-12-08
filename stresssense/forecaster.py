"""Deadline-aware stress forecaster (Gradient Boosting) + SHAP explanations."""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, precision_score, recall_score

from .features import FEATURES, FRIENDLY, build_inference_rows, build_training_set
from .synth_data import simulate_cohort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(ROOT, "artifacts")
MODEL_PATH = os.path.join(MODEL_DIR, "forecaster.joblib")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")
SPIKE = 70  # stress >= 70 counts as a "high-stress day"


def make_model():
    return GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                                     subsample=0.8, random_state=42)


def spike_metrics(y_true, y_pred):
    t, p = y_true >= SPIKE, y_pred >= SPIKE
    return {
        "spike_precision": float(precision_score(t, p, zero_division=0)),
        "spike_recall": float(recall_score(t, p, zero_division=0)),
    }


def evaluate(y_true, y_pred):
    out = {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }
    out.update(spike_metrics(y_true, y_pred))
    return out


def train(n_students=30, n_days=120, test_frac=0.2, verbose=True):
    daily, events = simulate_cohort(n_students, n_days)
    X, y, g = build_training_set(daily, events)
    test_ids = set(range(int(n_students * (1 - test_frac)), n_students))   # unseen students
    te = np.isin(g, list(test_ids))
    model = make_model().fit(X[~te], y[~te])
    pred = model.predict(X[te])

    metrics = {"model": evaluate(y[te], pred),
               "baseline_persistence": evaluate(y[te], X[te]["stress_t"].values),
               "per_horizon": {}}
    for h in (1, 2, 3):
        m = (X[te]["horizon"] == h).values
        metrics["per_horizon"][str(h)] = evaluate(y[te][m], pred[m])
    imp = sorted(zip(FEATURES, model.feature_importances_), key=lambda x: -x[1])
    metrics["feature_importance"] = {FRIENDLY[k]: float(v) for k, v in imp}

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    if verbose:
        print(json.dumps({k: metrics[k] for k in ("model", "baseline_persistence", "per_horizon")},
                         indent=2))
    return model, metrics


def load_model():
    if not os.path.exists(MODEL_PATH):
        model, _ = train(verbose=False)
        return model
    return joblib.load(MODEL_PATH)


def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH) as f:
            return json.load(f)
    return None


def forecast(daily, events, model=None):
    """Predict next 3 days. daily: DataFrame[date, stress, sleep, screen]; events: [date, type]."""
    model = model or load_model()
    X, dates = build_inference_rows(daily, events)
    preds = np.clip(model.predict(X), 0, 100)
    return pd.DataFrame({"date": dates, "predicted_stress": preds.round(1)}), X


def explain(X_row, model=None, top_k=3):
    """SHAP explanation for a single forecast row -> list of (friendly name, value, impact)."""
    import shap
    model = model or load_model()
    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X_row)[0]
    base = float(np.ravel(explainer.expected_value)[0])
    items = [(FRIENDLY[f], float(X_row.iloc[0][f]), float(v)) for f, v in zip(FEATURES, sv)]
    items = [i for i in items if i[0] != FRIENDLY["horizon"]]
    items.sort(key=lambda x: -abs(x[2]))
    return base, items[:top_k], items
