"""Train and evaluate remaining-useful-life models end to end.

    python -m src.train                    # simulated data (created automatically)
    python -m src.train --dataset FD001    # NASA's real data, after downloading it into data/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .data import SENSOR_NAMES, generate_synthetic, load_dataset, write_cmapss
from .features import add_rul, build_features, feature_columns, last_cycle, useful_sensors
from .model import candidate_models, evaluate, maintenance_schedule


def holdout_units(units: np.ndarray, frac: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.choice(units, size=max(1, int(len(units) * frac)), replace=False)


def run(data_dir: Path, dataset: str, out_dir: Path, seed: int = 42) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    if dataset == "SIM" and not (data_dir / "train_SIM.txt").exists():
        print("No simulated data yet, generating it ...")
        write_cmapss(*generate_synthetic(seed=7), data_dir=data_dir, name="SIM")

    train_raw, test_raw, true_rul = load_dataset(data_dir, dataset)
    sensors = useful_sensors(train_raw)
    print(f"{dataset}: {train_raw['unit'].nunique()} training engines, "
          f"{test_raw['unit'].nunique()} test engines, {len(sensors)} useful sensors")

    train_feats = build_features(add_rul(train_raw), sensors)
    test_feats = last_cycle(build_features(test_raw, sensors))
    cols = feature_columns(train_feats)

    # Pick a model on engines it never trained on, so the comparison is honest
    val_units = holdout_units(train_feats["unit"].unique(), 0.2, seed)
    is_val = train_feats["unit"].isin(val_units)
    fit_df, val_df = train_feats[~is_val], train_feats[is_val]

    results = {}
    for name, mdl in candidate_models(seed).items():
        mdl.fit(fit_df[cols], fit_df["rul"])
        results[name] = evaluate(val_df["rul"], mdl.predict(val_df[cols]))
        print(f"  {name:<18} validation RMSE {results[name]['rmse']:>6}")
    best = min(results, key=lambda n: results[n]["rmse"])
    print(f"Best model: {best}")

    # Refit the winner on every training engine, then score the untouched test set
    model = candidate_models(seed)[best].fit(train_feats[cols], train_feats["rul"])
    pred = pd.Series(np.clip(model.predict(test_feats[cols]), 0, None), index=test_feats.index)
    y_true = true_rul.reindex(pred.index)
    test_metrics = evaluate(y_true, pred)
    print(f"Test set: RMSE {test_metrics['rmse']}, MAE {test_metrics['mae']}, "
          f"NASA score {test_metrics['nasa_score']}")

    schedule = maintenance_schedule(pred, y_true)
    schedule.to_csv(out_dir / "maintenance_schedule.csv")
    joblib.dump({"model": model, "features": cols, "sensors": sensors}, out_dir / "model.joblib")

    metrics = {"dataset": dataset, "best_model": best, "validation": results, "test": test_metrics,
               "status_counts": schedule["status"].value_counts().to_dict()}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    _plot_predictions(y_true, pred, out_dir / "pred_vs_actual.png")
    _plot_engine(train_raw, sensors, model, cols, out_dir / "engine_life_curve.png")
    _plot_importance(model, val_df, cols, seed, out_dir / "sensor_importance.png")
    print(f"Saved model, schedule, metrics and charts to {out_dir}/")
    return metrics


def _plot_predictions(y_true, pred, path):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, pred, s=18, alpha=0.7, color="#2b6cb0")
    lim = max(y_true.max(), pred.max()) + 10
    ax.plot([0, lim], [0, lim], "--", color="#888", lw=1, label="perfect prediction")
    ax.axhspan(0, 20, color="#e53e3e", alpha=0.08, label="pull now zone")
    ax.set(xlabel="Actual cycles left", ylabel="Predicted cycles left",
           title="Predicted vs actual remaining life", xlim=(0, lim), ylim=(0, lim))
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _plot_engine(train_raw, sensors, model, cols, path):
    """Replay one engine's whole life and show the model tracking it down to failure."""
    unit = int(train_raw.groupby("unit")["cycle"].max().idxmax())
    eng = add_rul(train_raw[train_raw["unit"] == unit], cap=10_000)
    feats = build_features(eng, sensors)
    pred = np.clip(model.predict(feats[cols]), 0, None)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(feats["cycle"], feats["rul"], color="#444", lw=1.5, label="actual cycles left")
    ax.plot(feats["cycle"], pred, color="#2b6cb0", lw=1.5, label="model prediction")
    ax.axhline(20, color="#e53e3e", ls="--", lw=1, label="pull-now threshold")
    ax.set(xlabel="Cycle", ylabel="Remaining useful life (cycles)", title=f"Engine {unit}: run to failure")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _plot_importance(model, val_df, cols, seed, path):
    imp = permutation_importance(model, val_df[cols], val_df["rul"], n_repeats=3, random_state=seed, n_jobs=-1)
    by_sensor = pd.Series(imp.importances_mean, index=cols).groupby(lambda c: c.split("_")[0]).sum()
    top = by_sensor.sort_values().tail(10)
    labels = [f"{s} {SENSOR_NAMES.get(s, '')}".strip() for s in top.index]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(labels, top.values, color="#2b6cb0")
    ax.set(xlabel="Importance (drop in accuracy when scrambled)", title="Which sensors predict failure")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--dataset", default="SIM", help="SIM for simulated data, or FD001-FD004 for NASA's")
    p.add_argument("--out-dir", type=Path, default=Path("outputs"))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    run(a.data_dir, a.dataset, a.out_dir, a.seed)


if __name__ == "__main__":
    main()
