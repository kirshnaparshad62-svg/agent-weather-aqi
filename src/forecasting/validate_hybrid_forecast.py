import numpy as np
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/processed/live/hybrid_predictions.csv"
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
def validate_hybrid_predictions(df):
    required = {"horizon", "variable", "prediction"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = df.copy()
    df["prediction"] = pd.to_numeric(df["prediction"], errors="coerce")
    if df.duplicated(["horizon", "variable"]).any():
        raise ValueError("Duplicate horizon/variable predictions found.")
    expected_horizons = set(range(1, 25))
    actual_horizons = set(df["horizon"].dropna())
    if actual_horizons != expected_horizons:
        raise ValueError("Forecast must contain exactly horizons 1-24.")
    actual_targets = set(df["variable"].dropna())
    if actual_targets != set(TARGETS):
        raise ValueError(
            f"Unexpected or missing forecast targets. "
            f"Missing: {sorted(set(TARGETS) - actual_targets)}; "
            f"Unexpected: {sorted(actual_targets - set(TARGETS))}"
        )
    expected_rows = 24 * len(TARGETS)
    if len(df) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} predictions; found {len(df)}."
        )
    wide = df.pivot(
        index="horizon",
        columns="variable",
        values="prediction",
    ).sort_index()
    checks = {
        "All predictions finite": np.isfinite(wide[TARGETS]).all().all(),
        "US AQI non-negative": (wide["us_aqi"] >= 0).all(),
        "PM2.5 non-negative": (wide["pm2_5"] >= 0).all(),
        "Temperature finite": np.isfinite(wide["temperature_2m"]).all(),
        "Precipitation non-negative": (wide["precipitation"] >= 0).all(),
        "Rain probability within 0-100":
            wide["precipitation_probability"].between(0, 100).all(),
        "Humidity within 0-100":
            wide["relative_humidity_2m"].between(0, 100).all(),
        "UV non-negative": (wide["uv_index"] >= 0).all(),
        "Wind speed non-negative": (wide["wind_speed_10m"] >= 0).all(),
    }
    magnitude = np.sqrt(
        wide["wind_direction_sin"] ** 2
        + wide["wind_direction_cos"] ** 2
    )
    checks["Wind direction vector magnitude within 0.8-1.2"] = (
        magnitude.between(0.8, 1.2).all()
    )
    return checks, magnitude
def main():
    df = pd.read_csv(INPUT)
    checks, magnitude = validate_hybrid_predictions(df)
    print("PHYSICAL VALIDATION")
    print("=" * 50)
    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'}: {name}")
    print("\nWIND DIRECTION VECTOR MAGNITUDE")
    print(magnitude.describe().round(4).to_string())
    failures = [name for name, passed in checks.items() if not passed]
    print(f"\nChecks passed: {len(checks) - len(failures)}/{len(checks)}")
    if failures:
        raise ValueError(
            "Hybrid forecast validation failed: " + "; ".join(failures)
        )
    print("\nSUCCESS: All hybrid forecast checks passed.")
if __name__ == "__main__":
    main()
