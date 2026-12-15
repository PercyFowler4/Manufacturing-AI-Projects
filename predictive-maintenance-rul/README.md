# Predictive Maintenance: Remaining Useful Life Prediction

[![tests](https://github.com/PercyFowler4/Manufacturing-AI-Projects/actions/workflows/tests.yml/badge.svg)](https://github.com/PercyFowler4/Manufacturing-AI-Projects/actions/workflows/tests.yml)

A machine learning model that reads engine sensor data and predicts how many cycles each engine has left before it fails, then sorts the fleet into a maintenance schedule: **pull now**, **schedule PM**, or **healthy**.

## Why I built this

I lead a maintenance crew of skilled trades at an automotive engine plant, working on CNC machines, PLCs and robots. Most of our downtime comes from failures we didn't see coming. Preventive maintenance on a fixed calendar helps, but it either pulls parts that still had life left or misses the ones wearing out early.

This project asks a better question: *based on what the sensors are saying right now, how long until this machine fails?* It's the same question I'd want answered before deciding which machine gets my crew's attention this week.

## Results

On 100 test engines the model had never seen, each stopped partway through its life:

| Metric | Result |
|---|---|
| RMSE (cycles) | 19.9 |
| Mean absolute error (cycles) | 14.7 |
| NASA PHM08 score (lower is better) | 1,548 |

For reference, published results for classic machine learning models on NASA's FD001 set land around 18 to 20 RMSE.

| Predicted vs actual life left | One engine tracked from new to failure |
|---|---|
| ![Predicted vs actual](outputs/pred_vs_actual.png) | ![Engine life curve](outputs/engine_life_curve.png) |

![Sensor importance](outputs/sensor_importance.png)

The model tracks an engine flat at "healthy" early in its life, then follows it down closely as wear sets in. That's by design: the training target is capped at 125 cycles, because early on there's no wear signal to read and guessing an exact number would just be noise. What matters on the floor is accuracy near the end, and that's where the model is tightest.

## Maintenance schedule output

`outputs/maintenance_schedule.csv` ranks every engine by urgency:

| unit | predicted_rul | status | actual_rul |
|---|---|---|---|
| 7 | 5 | PULL NOW | 9 |
| 38 | 5 | PULL NOW | 7 |
| 2 | 7 | PULL NOW | 9 |
| 19 | 8 | PULL NOW | 13 |

Thresholds live in `src/model.py`: 20 cycles or fewer is **pull now**, 50 or fewer is **schedule PM**.

## How it works

1. **Data** (`src/data.py`): reads NASA's C-MAPSS turbofan files, or simulates engines in the exact same file format.
2. **Labels** (`src/features.py`): every row gets "cycles until failure," capped at 125.
3. **Features**: flat sensors that never change are dropped. For each remaining sensor, a 15-cycle rolling window gives the **mean** (level), **standard deviation** (how jumpy it is) and **slope** (which way it's trending). Windows are computed per engine, so one engine's data never leaks into another's.
4. **Model selection** (`src/train.py`): a linear baseline, a random forest and gradient boosting are compared on 20% of engines held out completely, so the comparison is honest. The winner is refit on all training engines.
5. **Scoring**: RMSE, MAE, and NASA's PHM08 score, which penalizes predicting failure *late* harder than predicting it early. A late call means an unplanned breakdown, and an early call just means a part pulled a little soon.
6. **Explainability**: permutation importance shows which sensors drive the prediction.

## Run it

```bash
pip install -r requirements.txt
python -m src.train          # simulated engines, generated on first run
python -m pytest             # 7 tests
```

### Using NASA's real data

1. Download the C-MAPSS dataset from [NASA's open data portal](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) (also on [data.gov](https://catalog.data.gov/dataset/cmapss-jet-engine-simulated-data)).
2. Copy `train_FD001.txt`, `test_FD001.txt` and `RUL_FD001.txt` into `data/`.
3. Run `python -m src.train --dataset FD001`. FD002 through FD004 work the same way.

The simulated data exists so the project runs out of the box. Its sensor baselines and failure timing are modeled on FD001, and the pipeline reads both without any code changes.

## Project layout

```
src/data.py       load NASA files or simulate engines
src/features.py   labels and rolling sensor features
src/model.py      models, metrics, maintenance buckets
src/train.py      end-to-end training, evaluation and charts
tests/            unit tests for the pipeline
outputs/          charts, metrics.json, maintenance_schedule.csv
```

## Next steps

- Train on FD002 and FD004, which mix six operating conditions and two failure modes
- Try an LSTM or 1D CNN on raw sensor sequences, the approach that tops published FD001 results
- Point the same pipeline at plant data: spindle load, vibration and temperature from CNC machines

## References

- A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation," PHM 2008. ([NASA dataset page](https://data.nasa.gov/dataset/simulating-degradation-data-for-prognostic-algorithm-development))
