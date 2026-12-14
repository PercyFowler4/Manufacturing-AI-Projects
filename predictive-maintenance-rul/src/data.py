"""Load NASA C-MAPSS turbofan files, or generate simulated data in the same format.

C-MAPSS files are space-separated text with 26 columns:
unit, cycle, 3 operating settings, and 21 sensor readings.
  train_XXX.txt  every engine runs until it fails
  test_XXX.txt   every engine stops at some point before failure
  RUL_XXX.txt    true remaining cycles for each test engine
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SETTING_COLS = ["op1", "op2", "op3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *SETTING_COLS, *SENSOR_COLS]

# What each sensor measures, from NASA's C-MAPSS documentation
SENSOR_NAMES = {
    "s2": "LPC outlet temp", "s3": "HPC outlet temp", "s4": "LPT outlet temp",
    "s7": "HPC outlet pressure", "s8": "fan speed", "s9": "core speed",
    "s11": "HPC static pressure", "s12": "fuel flow ratio", "s13": "corrected fan speed",
    "s14": "corrected core speed", "s15": "bypass ratio", "s17": "bleed enthalpy",
    "s20": "HPT coolant bleed", "s21": "LPT coolant bleed",
}


def read_cmapss_file(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, : len(COLUMNS)]
    df.columns = COLUMNS
    df[["unit", "cycle"]] = df[["unit", "cycle"]].astype(int)
    return df


def load_dataset(data_dir: str | Path, name: str):
    """Return (train, test, true_rul) for a dataset name such as FD001 or SIM."""
    data_dir = Path(data_dir)
    train = read_cmapss_file(data_dir / f"train_{name}.txt")
    test = read_cmapss_file(data_dir / f"test_{name}.txt")
    rul = pd.read_csv(data_dir / f"RUL_{name}.txt", sep=r"\s+", header=None).iloc[:, 0]
    true_rul = pd.Series(rul.to_numpy(), index=sorted(test["unit"].unique()), name="true_rul")
    return train, test, true_rul


# Simulated engines -----------------------------------------------------------
# Baseline values match the averages in NASA's FD001 set. Direction is how the
# sensor drifts as the engine wears (+1 up, -1 down, 0 no trend).
_SENSOR_PROFILE = {
    #      base      drift  noise
    "s1": (518.67,    0.0,   0.0),
    "s2": (642.50,    1.6,   0.45),
    "s3": (1590.0,   22.0,   5.5),
    "s4": (1408.0,   38.0,   7.5),
    "s5": (14.62,     0.0,   0.0),
    "s6": (21.61,     0.0,   0.001),
    "s7": (553.40,   -2.6,   0.8),
    "s8": (2388.06,   0.25,  0.06),
    "s9": (9065.0,   45.0,  18.0),
    "s10": (1.30,     0.0,   0.0),
    "s11": (47.50,    1.0,   0.25),
    "s12": (521.40,  -2.3,   0.65),
    "s13": (2388.06,  0.25,  0.07),
    "s14": (8143.0,  35.0,  15.0),
    "s15": (8.44,     0.12,  0.035),
    "s16": (0.03,     0.0,   0.0),
    "s17": (393.0,    5.0,   1.4),
    "s18": (2388.0,   0.0,   0.0),
    "s19": (100.0,    0.0,   0.0),
    "s20": (38.80,   -0.6,   0.17),
    "s21": (23.30,   -0.36,  0.1),
}


def _simulate_engine(rng: np.random.Generator, unit: int, life: int, stop_at: int) -> pd.DataFrame:
    t = np.arange(1, stop_at + 1)
    start_wear = rng.uniform(0.0, 0.08)            # engines start with different wear
    shape = rng.uniform(2.0, 3.2)                  # some wear out faster near the end
    wear = start_wear + (1 - start_wear) * (t / life) ** shape
    rows = {
        "unit": np.full_like(t, unit),
        "cycle": t,
        "op1": rng.normal(0, 0.0022, t.size).round(4),
        "op2": rng.normal(0, 0.0003, t.size).round(4),
        "op3": np.full(t.size, 100.0),
    }
    for col, (base, drift, noise) in _SENSOR_PROFILE.items():
        rows[col] = (base + drift * wear + rng.normal(0, noise, t.size) if noise else np.full(t.size, base)).round(4)
    return pd.DataFrame(rows, columns=COLUMNS)


def generate_synthetic(n_train: int = 100, n_test: int = 100, seed: int = 7):
    """Simulate run-to-failure engines. Returns (train, test, true_rul)."""
    rng = np.random.default_rng(seed)
    train = [_simulate_engine(rng, u, life, life)
             for u, life in enumerate(rng.integers(128, 363, n_train), start=1)]
    test, rul = [], []
    # Like NASA's FD001 test set, engines stop with 7 to 145 cycles of life left
    for u, life in enumerate(rng.integers(128, 363, n_test), start=1):
        remaining = int(rng.integers(7, 146))
        stop_at = max(31, life - remaining)
        test.append(_simulate_engine(rng, u, life, stop_at))
        rul.append(life - stop_at)
    true_rul = pd.Series(rul, index=range(1, n_test + 1), name="true_rul")
    return pd.concat(train, ignore_index=True), pd.concat(test, ignore_index=True), true_rul


def write_cmapss(train: pd.DataFrame, test: pd.DataFrame, true_rul: pd.Series, data_dir: str | Path, name: str) -> None:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(data_dir / f"train_{name}.txt", sep=" ", header=False, index=False)
    test.to_csv(data_dir / f"test_{name}.txt", sep=" ", header=False, index=False)
    true_rul.to_csv(data_dir / f"RUL_{name}.txt", sep=" ", header=False, index=False)
