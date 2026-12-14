"""Train, score and explain remaining-useful-life models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Maintenance thresholds, in cycles of remaining life
PULL_NOW = 20
SCHEDULE_SOON = 50


def candidate_models(seed: int = 42) -> dict:
    return {
        "linear_baseline": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=seed),
        "gradient_boosting": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=seed),
    }


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def nasa_score(y_true, y_pred) -> float:
    """PHM08 challenge score. Predicting failure late costs more than predicting it early,
    because a late call means an unplanned breakdown."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def evaluate(y_true, y_pred) -> dict:
    y_pred = np.clip(y_pred, 0, None)
    return {
        "rmse": round(rmse(y_true, y_pred), 2),
        "mae": round(float(np.mean(np.abs(np.asarray(y_true) - y_pred))), 2),
        "nasa_score": round(nasa_score(y_true, y_pred), 1),
    }


def maintenance_status(pred_rul: float) -> str:
    if pred_rul <= PULL_NOW:
        return "PULL NOW"
    if pred_rul <= SCHEDULE_SOON:
        return "SCHEDULE PM"
    return "HEALTHY"


def maintenance_schedule(pred: pd.Series, true_rul: pd.Series | None = None) -> pd.DataFrame:
    """Rank machines by urgency, the way a maintenance planner would read it."""
    out = pd.DataFrame({"predicted_rul": pred.round(0).astype(int)})
    out["status"] = out["predicted_rul"].map(maintenance_status)
    if true_rul is not None:
        out["actual_rul"] = true_rul.reindex(out.index)
    out.index.name = "unit"
    return out.sort_values("predicted_rul")
