import numpy as np
import pandas as pd

from src.data import COLUMNS, generate_synthetic, load_dataset, write_cmapss
from src.features import add_rul, build_features, last_cycle, useful_sensors
from src.model import maintenance_schedule, maintenance_status, nasa_score


def test_synthetic_matches_nasa_format(tmp_path):
    train, test, rul = generate_synthetic(n_train=5, n_test=4, seed=1)
    assert list(train.columns) == COLUMNS
    write_cmapss(train, test, rul, tmp_path, "T")
    tr, te, r = load_dataset(tmp_path, "T")
    assert tr.shape == train.shape and te["unit"].nunique() == 4 and len(r) == 4


def test_rul_counts_down_to_zero_and_is_capped():
    train, _, _ = generate_synthetic(n_train=3, n_test=1, seed=2)
    labeled = add_rul(train, cap=125)
    for _, eng in labeled.groupby("unit"):
        assert eng["rul"].iloc[-1] == 0
        assert eng["rul"].max() <= 125


def test_flat_sensors_are_dropped():
    train, _, _ = generate_synthetic(n_train=5, n_test=1, seed=3)
    sensors = useful_sensors(train)
    assert "s1" not in sensors and "s2" in sensors


def test_rolling_features_never_mix_engines():
    train, _, _ = generate_synthetic(n_train=2, n_test=1, seed=4)
    feats = build_features(train, ["s2"])
    first_of_unit2 = feats[feats["unit"] == 2].iloc[0]
    raw = train[(train["unit"] == 2) & (train["cycle"] == 1)]["s2"].iloc[0]
    assert np.isclose(first_of_unit2["s2_mean"], raw)


def test_last_cycle_is_one_row_per_engine():
    _, test, _ = generate_synthetic(n_train=1, n_test=6, seed=5)
    assert len(last_cycle(build_features(test, ["s2"]))) == 6


def test_late_predictions_cost_more_than_early_ones():
    assert nasa_score([50], [60]) > nasa_score([50], [40])


def test_maintenance_buckets():
    assert maintenance_status(5) == "PULL NOW"
    assert maintenance_status(35) == "SCHEDULE PM"
    assert maintenance_status(90) == "HEALTHY"
    sched = maintenance_schedule(pd.Series([90.0, 5.0, 35.0], index=[1, 2, 3]))
    assert list(sched.index) == [2, 3, 1]
