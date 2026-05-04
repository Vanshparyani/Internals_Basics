"""
Task 1 — Experiment Tracking & Model Comparison
Trains Lasso and GradientBoosting models, logs to MLflow, saves best model.
"""

import json
import os
import pickle

try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
    print("WARNING: mlflow not installed — tracking will be skipped. Install with: pip install mlflow")

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

# ── paths ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "training_data.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

EXPERIMENT_NAME = "ballotcast-voter-turnout-pct"
FEATURES = ["constituency_population", "candidates_count", "literacy_rate", "is_urban"]
TARGET = "voter_turnout_pct"

# ── load data ──────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── MLflow setup ───────────────────────────────────────────────────────────
if MLFLOW_AVAILABLE:
    mlflow.set_tracking_uri(f"file://{os.path.join(BASE_DIR, 'mlruns')}")
    mlflow.set_experiment(EXPERIMENT_NAME)

models_config = [
    {
        "name": "Lasso",
        "model": Lasso(alpha=1.0, max_iter=10000, random_state=42),
        "params": {"alpha": 1.0, "max_iter": 10000, "random_state": 42},
    },
    {
        "name": "GradientBoosting",
        "model": GradientBoostingRegressor(
            n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
        ),
        "params": {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 3,
            "random_state": 42,
        },
    },
]

results = []

for cfg in models_config:
    ctx = mlflow.start_run(run_name=cfg["name"]) if MLFLOW_AVAILABLE else __import__("contextlib").nullcontext()
    with ctx:
        if MLFLOW_AVAILABLE:
            mlflow.set_tag("priority", "high")
            for k, v in cfg["params"].items():
                mlflow.log_param(k, v)

        # train
        cfg["model"].fit(X_train, y_train)
        preds = cfg["model"].predict(X_test)

        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))

        if MLFLOW_AVAILABLE:
            mlflow.log_metric("mae", mae)
            mlflow.log_metric("rmse", rmse)
            mlflow.sklearn.log_model(cfg["model"], cfg["name"])

        results.append({"name": cfg["name"], "mae": round(mae, 4), "rmse": round(rmse, 4)})
        print(f"{cfg['name']:20s}  MAE={mae:.4f}  RMSE={rmse:.4f}")

# ── pick best model ────────────────────────────────────────────────────────
best = min(results, key=lambda r: r["rmse"])
best_name = best["name"]
best_rmse = best["rmse"]

# save best model to disk
best_cfg = next(c for c in models_config if c["name"] == best_name)
model_path = os.path.join(MODELS_DIR, "best_model.pkl")
with open(model_path, "wb") as f:
    pickle.dump(best_cfg["model"], f)

# save model name for other scripts
meta_path = os.path.join(MODELS_DIR, "best_model_meta.json")
with open(meta_path, "w") as f:
    json.dump({"model_name": best_name, "rmse": best_rmse}, f)

print(f"\nBest model: {best_name} (RMSE={best_rmse})")

# ── write result JSON ──────────────────────────────────────────────────────
output = {
    "experiment_name": EXPERIMENT_NAME,
    "models": results,
    "best_model": best_name,
    "best_metric_name": "rmse",
    "best_metric_value": best_rmse,
}

result_path = os.path.join(RESULTS_DIR, "step1_s1.json")
with open(result_path, "w") as f:
    json.dump(output, f, indent=2)

print(f"Results saved to {result_path}")
