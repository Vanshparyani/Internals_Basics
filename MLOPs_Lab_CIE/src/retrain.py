"""
Task 4 — Retraining Pipeline
Combines training + new data, retrains champion model type,
promotes if RMSE improves by >= 1.0.
"""

import json
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_PATH = os.path.join(BASE_DIR, "data", "training_data.csv")
NEW_DATA_PATH = os.path.join(BASE_DIR, "data", "new_data.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CHAMPION_PATH = os.path.join(MODELS_DIR, "best_model.pkl")
META_PATH = os.path.join(MODELS_DIR, "best_model_meta.json")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

FEATURES = ["constituency_population", "candidates_count", "literacy_rate", "is_urban"]
TARGET = "voter_turnout_pct"
MIN_IMPROVEMENT = 1.0

# ── load champion meta ─────────────────────────────────────────────────────
with open(META_PATH) as f:
    meta = json.load(f)

champion_model_name = meta["model_name"]
champion_rmse_reported = meta["rmse"]

print(f"Champion model: {champion_model_name}  (RMSE from Task 1: {champion_rmse_reported})")

# ── load datasets ──────────────────────────────────────────────────────────
df_train = pd.read_csv(TRAIN_PATH)
df_new = pd.read_csv(NEW_DATA_PATH)
df_combined = pd.concat([df_train, df_new], ignore_index=True)

original_rows = len(df_train)
new_rows = len(df_new)
combined_rows = len(df_combined)

print(f"Original rows: {original_rows}, New rows: {new_rows}, Combined: {combined_rows}")

# ── shared test set from combined data ─────────────────────────────────────
X_combined = df_combined[FEATURES]
y_combined = df_combined[TARGET]

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_combined, y_combined, test_size=0.2, random_state=42
)

# ── evaluate champion on combined test set ─────────────────────────────────
with open(CHAMPION_PATH, "rb") as f:
    champion_model = pickle.load(f)

champ_preds = champion_model.predict(X_test_c)
champion_rmse = float(np.sqrt(mean_squared_error(y_test_c, champ_preds)))
print(f"Champion RMSE on combined test set: {champion_rmse:.4f}")

# ── build fresh model of same type ────────────────────────────────────────
def build_model(name):
    if name == "Lasso":
        return Lasso(alpha=1.0, max_iter=10000, random_state=42)
    return GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
    )

retrained_model = build_model(champion_model_name)
retrained_model.fit(X_train_c, y_train_c)

retrained_preds = retrained_model.predict(X_test_c)
retrained_rmse = float(np.sqrt(mean_squared_error(y_test_c, retrained_preds)))
print(f"Retrained RMSE on combined test set: {retrained_rmse:.4f}")

# ── promotion decision ─────────────────────────────────────────────────────
improvement = round(champion_rmse - retrained_rmse, 4)
print(f"Improvement: {improvement:.4f} (threshold: {MIN_IMPROVEMENT})")

if improvement >= MIN_IMPROVEMENT:
    action = "promoted"
    # overwrite champion
    with open(CHAMPION_PATH, "wb") as f:
        pickle.dump(retrained_model, f)
    meta_update = {"model_name": champion_model_name, "rmse": round(retrained_rmse, 4)}
    with open(META_PATH, "w") as f:
        json.dump(meta_update, f)
    print("✓ Retrained model PROMOTED.")
else:
    action = "kept_champion"
    print("✗ Champion kept (improvement below threshold).")

# ── save result JSON ───────────────────────────────────────────────────────
output = {
    "original_data_rows": original_rows,
    "new_data_rows": new_rows,
    "combined_data_rows": combined_rows,
    "champion_rmse": round(champion_rmse, 4),
    "retrained_rmse": round(retrained_rmse, 4),
    "improvement": improvement,
    "min_improvement_threshold": MIN_IMPROVEMENT,
    "action": action,
    "comparison_metric": "rmse",
}

result_path = os.path.join(RESULTS_DIR, "step4_s8.json")
with open(result_path, "w") as f:
    json.dump(output, f, indent=2)

print(f"Results saved to {result_path}")
