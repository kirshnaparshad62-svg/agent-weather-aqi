import numpy as np
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "data/processed/live"
BASELINE_FILE = LIVE / "live_naive_predictions.csv"
RIDGE_FILE = LIVE / "live_predictions.csv"
OUTPUT_FILE = LIVE / "hybrid_predictions.csv"
RIDGE_VARIABLES = {
    "us_aqi",
    "relative_humidity_2m",
    "wind_speed_10m",
}
base = pd.read_csv(BASELINE_FILE)
ridge = pd.read_csv(RIDGE_FILE)
for df, columns in [
    (base, ["forecast_origin_time", "target_time"]),
    (ridge, ["forecast_origin_time", "forecast_time"]),
]:
    for col in columns:
        df[col] = pd.to_datetime(df[col], utc=True, errors="raise")
ridge = ridge[ridge["feature_set"] == "full_retrospective"].copy()
if len(ridge) != 24:
    raise ValueError("Expected exactly 24 full-retrospective Ridge rows.")
if base["forecast_origin_time"].nunique() != 1:
    raise ValueError("Baseline contains multiple forecast origins.")
if ridge["forecast_origin_time"].nunique() != 1:
    raise ValueError("Ridge contains multiple forecast origins.")
if base["forecast_origin_time"].iloc[0] != ridge["forecast_origin_time"].iloc[0]:
    raise ValueError("Forecast origins do not match.")
if set(base["horizon"]) != set(range(1, 25)):
    raise ValueError("Baseline horizons are incomplete.")
if set(ridge["horizon_hours"]) != set(range(1, 25)):
    raise ValueError("Ridge horizons are incomplete.")
ridge_rows = []
for _, row in ridge.iterrows():
    for variable in RIDGE_VARIABLES:
        ridge_rows.append({
            "forecast_origin_time": row["forecast_origin_time"],
            "target_time": row["forecast_time"],
            "horizon": int(row["horizon_hours"]),
            "variable": variable,
            "prediction": float(row[variable]),
            "method": "full_retrospective_ridge",
        })
ridge_long = pd.DataFrame(ridge_rows)
base_selected = base[
    ~base["variable"].isin(RIDGE_VARIABLES)
].copy()
base_selected["method"] = "seasonal_naive_24h"
hybrid = pd.concat(
    [
        ridge_long,
        base_selected[
            [
                "forecast_origin_time",
                "target_time",
                "horizon",
                "variable",
                "prediction",
                "method",
            ]
        ],
    ],
    ignore_index=True,
)
hybrid = hybrid.sort_values(
    ["horizon", "variable"]
).reset_index(drop=True)
if len(hybrid) != 240:
    raise ValueError(f"Expected 240 predictions, found {len(hybrid)}.")
if hybrid.duplicated(["horizon", "variable"]).any():
    raise ValueError("Duplicate variable/horizon predictions found.")
if hybrid["prediction"].isna().any():
    raise ValueError("Missing predictions found.")
if not np.isfinite(hybrid["prediction"]).all():
    raise ValueError("Non-finite predictions found.")
if hybrid["variable"].nunique() != 10:
    raise ValueError("Expected 10 forecast variables.")
if hybrid["horizon"].nunique() != 24:
    raise ValueError("Expected 24 forecast horizons.")
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
hybrid.to_csv(OUTPUT_FILE, index=False)
print("HYBRID FORECAST CREATED")
print("=" * 50)
print("Forecast origin:", hybrid["forecast_origin_time"].iloc[0])
print("Predictions:", len(hybrid))
print("\nMethods:")
print(hybrid.groupby(["variable", "method"]).size().to_string())
print("\nPrediction ranges:")
print(
    hybrid.groupby(["variable", "method"])["prediction"]
    .agg(["min", "max"])
    .round(3)
    .to_string()
)
print("\nSaved:", OUTPUT_FILE)
print("\nSUCCESS")
