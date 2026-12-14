"""Turn raw sensor logs into model features."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import SENSOR_COLS

RUL_CAP = 125      # early in life the engine is "healthy"; cap the target so the model
                   # focuses on the stretch where wear actually shows up
WINDOW = 15        # cycles in the rolling window


def add_rul(train: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """Label each training row with remaining cycles until failure."""
    df = train.copy()
    last = df.groupby("unit")["cycle"].transform("max")
    df["rul"] = (last - df["cycle"]).clip(upper=cap)
    return df


def useful_sensors(train: pd.DataFrame, min_std: float = 1e-3) -> list[str]:
    """Drop sensors that never change; they carry no signal."""
    return [c for c in SENSOR_COLS if train[c].std() > min_std]


def _slope(values: np.ndarray) -> float:
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values))
    return float(np.polyfit(x, values, 1)[0])


def build_features(df: pd.DataFrame, sensors: list[str], window: int = WINDOW) -> pd.DataFrame:
    """Rolling mean, spread and trend of each sensor, computed per engine."""
    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    g = df.groupby("unit")[sensors]
    feats = pd.DataFrame({"unit": df["unit"], "cycle": df["cycle"]})
    means = g.rolling(window, min_periods=1).mean().reset_index(level=0, drop=True)
    stds = g.rolling(window, min_periods=2).std().reset_index(level=0, drop=True).fillna(0)
    slopes = g.rolling(window, min_periods=2).apply(_slope, raw=True).reset_index(level=0, drop=True).fillna(0)
    for s in sensors:
        feats[f"{s}_mean"] = means[s]
        feats[f"{s}_std"] = stds[s]
        feats[f"{s}_slope"] = slopes[s]
    if "rul" in df.columns:
        feats["rul"] = df["rul"]
    return feats


def last_cycle(feats: pd.DataFrame) -> pd.DataFrame:
    """The most recent reading for each engine: what you'd score in the plant today."""
    return feats.sort_values("cycle").groupby("unit").tail(1).set_index("unit").sort_index()


def feature_columns(feats: pd.DataFrame) -> list[str]:
    return [c for c in feats.columns if c not in ("unit", "cycle", "rul")]
