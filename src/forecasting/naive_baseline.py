
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

HISTORICAL_FILE = (
    ROOT / "data/processed/historical/"
    "weather_aqi_historical_merged.csv"
)

SPLIT_DIR = ROOT / "data/processed/historical/splits"

OUTPUT_DIR = ROOT / "reports/forecasting"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SPLITS = ["train", "validation", "test"]

TARGET_VARIABLES = [
    "us_aqi",
    "pm2_5",
    "temperature_2m",
    "precipitation",
    "precipitation_probability",
    "relative_humidity_2m",
    "uv_index",
    "wind_speed_10m",
    "wind_direction_sin",
    "wind_direction_cos",
]

HORIZONS = range(1, 25)

BASELINE_LAG_HOURS = 24


# --------------------------------------------------
# 2. LOAD HISTORICAL DATA
# --------------------------------------------------

historical = pd.read_csv(
    HISTORICAL_FILE,
    parse_dates=["time"],
)

historical["time"] = pd.to_datetime(
    historical["time"],
    utc=True,
)

historical = historical.set_index("time").sort_index()

if historical.index.has_duplicates:
    raise ValueError("Duplicate historical timestamps found.")

# Convert wind direction into circular components.

wind_radians = np.deg2rad(
    historical["wind_direction_10m"]
)

historical["wind_direction_sin"] = np.sin(wind_radians)
historical["wind_direction_cos"] = np.cos(wind_radians)

print("Historical data loaded:", historical.shape)


# --------------------------------------------------
# 3. EVALUATE EACH DATA SPLIT
# --------------------------------------------------

all_results = []

for split_name in SPLITS:

    print(f"\nProcessing {split_name.upper()} split...")

    split_file = SPLIT_DIR / f"{split_name}.csv"

    df = pd.read_csv(
        split_file,
        parse_dates=["forecast_origin_time"],
    )

    df["forecast_origin_time"] = pd.to_datetime(
        df["forecast_origin_time"],
        utc=True,
    )

    split_results = []

    for variable in TARGET_VARIABLES:

        for horizon in HORIZONS:

            target_col = f"target_{variable}_h{horizon:02d}"
            target_time_col = f"target_time_h{horizon:02d}"

            if target_col not in df.columns:
                raise ValueError(
                    f"Missing target column: {target_col}"
                )

            target_times = pd.to_datetime(
                df[target_time_col],
                utc=True,
            )

            baseline_times = (
                target_times
                - pd.Timedelta(hours=BASELINE_LAG_HOURS)
            )

            # The baseline must never use a value
            # later than the forecast origin.

            if (baseline_times > df["forecast_origin_time"]).any():
                raise ValueError(
                    f"Future leakage detected: {variable}, "
                    f"horizon {horizon}"
                )

            y_true = df[target_col].to_numpy()

            y_pred = historical[variable].reindex(
                baseline_times
            ).to_numpy()

            if np.isnan(y_pred).any():
                raise ValueError(
                    f"Missing baseline observations: {variable}, "
                    f"horizon {horizon}"
                )

            mae = mean_absolute_error(y_true, y_pred)

            rmse = np.sqrt(
                mean_squared_error(y_true, y_pred)
            )

            r2 = r2_score(y_true, y_pred)

            split_results.append({
                "split": split_name,
                "variable": variable,
                "horizon": horizon,
                "samples": len(y_true),
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
            })

    results_df = pd.DataFrame(split_results)

    output_file = (
        OUTPUT_DIR
        / f"naive_baseline_{split_name}.csv"
    )

    results_df.to_csv(output_file, index=False)

    all_results.append(results_df)

    print("Saved:", output_file)
    print("Evaluated combinations:", len(results_df))


# --------------------------------------------------
# 4. SAVE COMBINED RESULTS
# --------------------------------------------------

combined = pd.concat(
    all_results,
    ignore_index=True,
)

combined.to_csv(
    OUTPUT_DIR / "naive_baseline_all_splits.csv",
    index=False,
)


# --------------------------------------------------
# 5. GENERATE OVERALL METRICS
# --------------------------------------------------

summary = (
    combined.groupby(["split", "variable"])
    .agg(
        mean_mae=("mae", "mean"),
        mean_rmse=("rmse", "mean"),
        mean_r2=("r2", "mean"),
    )
    .reset_index()
)

summary.to_csv(
    OUTPUT_DIR / "naive_baseline_summary.csv",
    index=False,
)

print("\nBASELINE EVALUATION COMPLETED")
print("=" * 60)

print(summary.round(4).to_string(index=False))

print("\nReports saved in:", OUTPUT_DIR)
