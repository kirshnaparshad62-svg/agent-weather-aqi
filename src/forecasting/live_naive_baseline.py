import numpy as np
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
OUTPUT = ROOT / "data/processed/live/live_naive_predictions.csv"
TARGETS = [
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
def build_seasonal_naive_predictions(observed, origin, targets=TARGETS):
    """Build 24-hour seasonal-naive predictions using observations only."""
    observed = observed.loc[observed.index <= origin]
    rows = []
    for horizon in range(1, 25):
        baseline_time = origin + pd.Timedelta(hours=horizon - 24)
        if baseline_time not in observed.index:
            raise ValueError(
                f"Missing baseline observation: {baseline_time}"
            )
        for variable in targets:
            value = observed.at[baseline_time, variable]
            if not np.isfinite(value):
                raise ValueError(f"Invalid baseline value: {variable}")
            rows.append({
                "forecast_origin_time": origin,
                "target_time": origin + pd.Timedelta(hours=horizon),
                "horizon": horizon,
                "variable": variable,
                "prediction": float(value),
                "method": "seasonal_naive_24h",
            })
    return pd.DataFrame(rows)
def main():
    weather = pd.read_csv(RAW / "weather_hourly_raw.csv")
    air = pd.read_csv(RAW / "air_quality_hourly_raw.csv")
    for df in (weather, air):
        df["time"] = pd.to_datetime(df["time"], utc=True, errors="raise")
    weather = weather.set_index("time").sort_index()
    air = air.set_index("time").sort_index()
    if weather.index.has_duplicates or air.index.has_duplicates:
        raise ValueError("Duplicate timestamps found in live input.")
    if not weather.index.equals(air.index):
        raise ValueError("Weather and air-quality timestamps do not align.")
    current_times = weather.index[
        weather["time_relation"].astype(str).str.lower().eq("current")
    ]
    air_current_times = air.index[
        air["time_relation"].astype(str).str.lower().eq("current")
    ]
    if len(current_times) != 1 or not current_times.equals(air_current_times):
        raise ValueError("Expected exactly one aligned current timestamp.")
    origin = current_times[0]
    # Combine only observed past/current data. Exclude provider forecasts.
    observed = weather.loc[weather.index <= origin].join(
        air.loc[air.index <= origin],
        how="inner",
        rsuffix="_air",
    )
    if len(observed) < 169:
        raise ValueError("Insufficient past/current observations.")
    expected_index = pd.date_range(
        end=origin, periods=len(observed), freq="h", tz="UTC"
    )
    if not observed.index.equals(expected_index):
        raise ValueError("Observed input is not hourly and continuous.")
    direction = np.deg2rad(observed["wind_direction_10m"])
    observed["wind_direction_sin"] = np.sin(direction)
    observed["wind_direction_cos"] = np.cos(direction)
    result = build_seasonal_naive_predictions(observed, origin)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUTPUT, index=False)
    print("LIVE SEASONAL-NAIVE BASELINE")
    print("-" * 45)
    print("Forecast origin:", origin)
    print("Predictions:", len(result))
    print("Variables:", result["variable"].nunique())
    print("Horizons:", result["horizon"].nunique())
    print("Missing predictions:", result["prediction"].isna().sum())
    print("Saved:", OUTPUT)
    print("\nSUCCESS")
if __name__ == "__main__":
    main()
