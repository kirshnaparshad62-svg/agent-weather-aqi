from pathlib import Path
import numpy as np
import pandas as pd
PROJECT_ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "historical"
    / "weather_aqi_historical_merged.csv"
)
OUTPUT_FOLDER = (
    PROJECT_ROOT / "data" / "processed" / "historical"
)
OUTPUT_FILE = OUTPUT_FOLDER / "historical_forecasting_features.csv"
TIMEZONE = "Asia/Karachi"
FORECAST_HORIZON = 24
LAG_HOURS = [1, 3, 6, 12, 24]
ROLLING_WINDOWS = [3, 6, 12, 24]
BASE_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "surface_pressure",
    "cloud_cover",
    "us_aqi",
    "european_aqi",
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
]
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
PREDICTOR_VARIABLES = BASE_VARIABLES + [
    "wind_direction_sin",
    "wind_direction_cos",
]
def build_forecasting_features(data):
    """Validate historical data and build leakage-aware forecasting rows."""
    df = data.copy()
    if df.empty:
        raise ValueError("Historical dataset is empty.")
    required_columns = (
        ["time", "wind_direction_10m"]
        + BASE_VARIABLES
        + ["precipitation_probability", "uv_index"]
    )
    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )
    df["time"] = (
        pd.to_datetime(df["time"], utc=True, errors="raise")
        .dt.tz_convert(TIMEZONE)
    )
    df = df.sort_values("time").reset_index(drop=True)
    if df["time"].isna().any():
        raise ValueError("Missing timestamps detected.")
    if df["time"].duplicated().any():
        raise ValueError("Duplicate timestamps detected.")
    intervals = df["time"].diff().iloc[1:]
    if not intervals.eq(pd.Timedelta(hours=1)).all():
        raise ValueError(
            "Historical data is not continuous hourly."
        )
    numeric_columns = (
        BASE_VARIABLES
        + [
            "wind_direction_10m",
            "precipitation_probability",
            "uv_index",
        ]
    )
    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column], errors="raise"
        )
    if df[numeric_columns].isnull().any().any():
        raise ValueError(
            "Missing values found in historical input variables."
        )
    if not df["precipitation_probability"].between(0, 100).all():
        raise ValueError(
            "Precipitation probability must be between 0 and 100."
        )
    if (df["uv_index"] < 0).any():
        raise ValueError("UV Index cannot contain negative values.")
    wind_radians = np.deg2rad(df["wind_direction_10m"])
    df["wind_direction_sin"] = np.sin(wind_radians)
    df["wind_direction_cos"] = np.cos(wind_radians)
    features = pd.DataFrame(index=df.index)
    features["forecast_origin_time"] = df["time"]
    for column in PREDICTOR_VARIABLES:
        features[column] = df[column]
    for column in PREDICTOR_VARIABLES:
        for lag in LAG_HOURS:
            features[f"{column}_lag_{lag}h"] = (
                df[column].shift(lag)
            )
    for column in PREDICTOR_VARIABLES:
        for window in ROLLING_WINDOWS:
            rolling = df[column].rolling(
                window=window,
                min_periods=window,
            )
            features[f"{column}_rolling_mean_{window}h"] = (
                rolling.mean()
            )
            features[f"{column}_rolling_std_{window}h"] = (
                rolling.std()
            )
    time = df["time"]
    features["hour"] = time.dt.hour
    features["day_of_week"] = time.dt.day_of_week
    features["day_of_month"] = time.dt.day
    features["month"] = time.dt.month
    features["is_weekend"] = (
        features["day_of_week"] >= 5
    ).astype(int)
    features["hour_sin"] = np.sin(
        2 * np.pi * features["hour"] / 24
    )
    features["hour_cos"] = np.cos(
        2 * np.pi * features["hour"] / 24
    )
    features["day_sin"] = np.sin(
        2 * np.pi * features["day_of_week"] / 7
    )
    features["day_cos"] = np.cos(
        2 * np.pi * features["day_of_week"] / 7
    )
    features["month_sin"] = np.sin(
        2 * np.pi * (features["month"] - 1) / 12
    )
    features["month_cos"] = np.cos(
        2 * np.pi * (features["month"] - 1) / 12
    )
    targets = pd.DataFrame(index=df.index)
    target_timestamps = pd.DataFrame(index=df.index)
    for horizon in range(1, FORECAST_HORIZON + 1):
        target_timestamps[f"target_time_h{horizon:02d}"] = (
            df["time"].shift(-horizon)
        )
        for column in TARGET_VARIABLES:
            targets[f"target_{column}_h{horizon:02d}"] = (
                df[column].shift(-horizon)
            )
    forecast_df = pd.concat(
        [features, target_timestamps, targets],
        axis=1,
    )
    forecast_df = forecast_df.dropna().reset_index(drop=True)
    if forecast_df.empty:
        raise ValueError(
            "No valid forecasting records were generated."
        )
    for horizon in range(1, FORECAST_HORIZON + 1):
        column = f"target_time_h{horizon:02d}"
        expected = (
            forecast_df["forecast_origin_time"]
            + pd.Timedelta(hours=horizon)
        )
        actual = pd.to_datetime(
            forecast_df[column], utc=True
        ).dt.tz_convert(TIMEZONE)
        if not actual.reset_index(drop=True).equals(
            expected.reset_index(drop=True)
        ):
            raise ValueError(
                f"Target timestamp mismatch at horizon {horizon}."
            )
    feature_columns = features.columns.drop(
        "forecast_origin_time"
    ).tolist()
    target_columns = targets.columns.tolist()
    if forecast_df[feature_columns].isnull().any().any():
        raise ValueError("Missing values in forecasting features.")
    if forecast_df[target_columns].isnull().any().any():
        raise ValueError("Missing values in future targets.")
    if forecast_df["forecast_origin_time"].duplicated().any():
        raise ValueError("Duplicate forecast origins detected.")
    if len(feature_columns) != 235:
        raise ValueError(
            f"Expected 235 features, found {len(feature_columns)}."
        )
    if len(target_columns) != 240:
        raise ValueError(
            f"Expected 240 target values, found {len(target_columns)}."
        )
    for column in ["precipitation_probability", "uv_index"]:
        if column in PREDICTOR_VARIABLES:
            raise ValueError(
                f"{column} should not be a predictor."
            )
    return forecast_df
def main():
    print("\nHISTORICAL FORECASTING FEATURE ENGINEERING")
    print("-" * 55)
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Historical dataset not found: {INPUT_FILE}"
        )
    df = pd.read_csv(INPUT_FILE)
    print("Original dataset shape:", df.shape)
    forecast_df = build_forecasting_features(df)
    print("Timestamp validation: PASSED")
    print("Future target alignment: PASSED")
    print("Feature and target completeness: PASSED")
    print("Predictor columns: 235")
    print("Target value columns: 240")
    print("Target timestamp columns: 24")
    print("Final dataset shape:", forecast_df.shape)
    print("\nForecast origin range:")
    print(forecast_df["forecast_origin_time"].min())
    print("to")
    print(forecast_df["forecast_origin_time"].max())
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
    temporary_file = OUTPUT_FILE.with_name(
        OUTPUT_FILE.name + ".tmp"
    )
    try:
        forecast_df.to_csv(temporary_file, index=False)
        temporary_file.replace(OUTPUT_FILE)
    finally:
        if temporary_file.exists():
            temporary_file.unlink()
    print("\nSaved dataset:", OUTPUT_FILE)
    print("\nHISTORICAL FEATURE ENGINEERING COMPLETED!")
if __name__ == "__main__":
    main()
