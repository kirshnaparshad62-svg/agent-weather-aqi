import json
from pathlib import Path
import numpy as np
import pandas as pd
# ==================================================
# CONFIGURATION
# ==================================================
WEATHER_PATH = Path("data/raw/weather_hourly_raw.csv")
AIR_QUALITY_PATH = Path("data/raw/air_quality_hourly_raw.csv")
METADATA_PATH = Path("reports/forecasting/model_metadata.json")
OUTPUT_DIR = Path("data/processed/live")
OUTPUT_PATH = OUTPUT_DIR / "live_features.csv"
TIMEZONE = "Asia/Karachi"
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
PREDICTOR_VARIABLES = BASE_VARIABLES + [
    "wind_direction_sin",
    "wind_direction_cos",
]
LAG_HOURS = [1, 3, 6, 12, 24]
ROLLING_WINDOWS = [3, 6, 12, 24]
CALENDAR_FEATURES = [
    "hour",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "month_sin",
    "month_cos",
]
# ==================================================
# HELPERS
# ==================================================
def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return pd.read_csv(path)
def validate_source(df, source_name):
    required = [
        "time",
        "time_relation",
        "latitude",
        "longitude",
        "timezone",
    ]
    missing = [column for column in required if column not in df]
    if missing:
        raise ValueError(
            f"{source_name} is missing columns: {missing}"
        )
    df = df.copy()
    df["time"] = (
        pd.to_datetime(
            df["time"],
            utc=True,
            errors="raise",
        )
        .dt.tz_convert(TIMEZONE)
    )
    df["time_relation"] = (
        df["time_relation"]
        .astype(str)
        .str.strip()
        .str.lower()
    )
    if df["time"].isna().any():
        raise ValueError(
            f"{source_name} contains missing timestamps."
        )
    if df["time"].duplicated().any():
        raise ValueError(
            f"{source_name} contains duplicate timestamps."
        )
    allowed = {"past", "current", "forecast"}
    unexpected = set(df["time_relation"].unique()) - allowed
    if unexpected:
        raise ValueError(
            f"{source_name} has unexpected time_relation values: "
            f"{unexpected}"
        )
    current_rows = df.loc[
        df["time_relation"] == "current"
    ]
    if len(current_rows) != 1:
        raise ValueError(
            f"{source_name} must contain exactly one current row. "
            f"Found: {len(current_rows)}"
        )
    return df


def main():
    # ==================================================
    # 1. LOAD AND VALIDATE SOURCE DATA
    # ==================================================
    print("\nLoading live weather and air-quality data...")
    weather = validate_source(
        load_csv(WEATHER_PATH),
        "Weather data",
    )
    air_quality = validate_source(
        load_csv(AIR_QUALITY_PATH),
        "Air-quality data",
    )
    weather_current = weather.loc[
        weather["time_relation"] == "current",
        "time",
    ].iloc[0]
    aqi_current = air_quality.loc[
        air_quality["time_relation"] == "current",
        "time",
    ].iloc[0]
    if weather_current != aqi_current:
        raise ValueError(
            "Weather and air-quality current timestamps do not match."
        )
    forecast_origin = weather_current
    print("Forecast origin:", forecast_origin)
    # ==================================================
    # 2. CHECK TIMESTAMP ALIGNMENT
    # ==================================================
    merged = weather.merge(
        air_quality,
        on="time",
        how="outer",
        suffixes=("_weather", "_aqi"),
        indicator=True,
        validate="one_to_one",
    )
    if not merged["_merge"].eq("both").all():
        unmatched = merged.loc[
            merged["_merge"] != "both",
            ["time", "_merge"],
        ]
        raise ValueError(
            "Weather and air-quality timestamps do not fully align:\n"
            f"{unmatched.head(10)}"
        )
    merged = merged.drop(columns="_merge")
    if not merged["time_relation_weather"].equals(
        merged["time_relation_aqi"]
    ):
        raise ValueError(
            "Weather and air-quality time classifications differ."
        )
    merged["time_relation"] = merged["time_relation_weather"]
    # ==================================================
    # 3. EXCLUDE FUTURE OBSERVATIONS
    # ==================================================
    past_and_current = merged.loc[
        (merged["time"] <= forecast_origin)
        & merged["time_relation"].isin(["past", "current"])
    ].copy()
    past_and_current = (
        past_and_current
        .sort_values("time")
        .reset_index(drop=True)
    )
    if len(past_and_current) < 25:
        raise ValueError(
            "At least 25 past/current hourly observations are required. "
            f"Found: {len(past_and_current)}"
        )
    if past_and_current["time"].max() != forecast_origin:
        raise ValueError(
            "The final input row is not the expected forecast origin."
        )
    if (past_and_current["time"] > forecast_origin).any():
        raise ValueError(
            "Future observations were found in the input data."
        )
    if (
        past_and_current["time_relation"] == "current"
    ).sum() != 1:
        raise ValueError(
            "Filtered data must contain exactly one current observation."
        )
    time_difference = past_and_current["time"].diff().iloc[1:]
    if not time_difference.eq(pd.Timedelta(hours=1)).all():
        raise ValueError(
            "Past/current observations are not continuous hourly."
        )
    print("\nLIVE INPUT VALIDATION")
    print("-" * 55)
    print("Past/current rows:", len(past_and_current))
    print("First timestamp:", past_and_current["time"].min())
    print("Last timestamp:", past_and_current["time"].max())
    print("Future rows excluded:", len(merged) - len(past_and_current))
    # ==================================================
    # 4. CHECK SOURCE GRID COORDINATES
    # ==================================================
    weather_lat = past_and_current["latitude_weather"].dropna().unique()
    weather_lon = past_and_current["longitude_weather"].dropna().unique()
    aqi_lat = past_and_current["latitude_aqi"].dropna().unique()
    aqi_lon = past_and_current["longitude_aqi"].dropna().unique()
    if any(len(values) != 1 for values in [
        weather_lat, weather_lon, aqi_lat, aqi_lon
    ]):
        raise ValueError(
            "Source coordinates are inconsistent across observations."
        )
    print("\nSOURCE GRID COORDINATES")
    print("-" * 55)
    print(
        f"Weather: {weather_lat[0]}, {weather_lon[0]}"
    )
    print(
        f"Air quality: {aqi_lat[0]}, {aqi_lon[0]}"
    )
    # ==================================================
    # 5. PREPARE MODEL INPUT VARIABLES
    # ==================================================
    df = pd.DataFrame(index=past_and_current.index)
    df["time"] = past_and_current["time"]
    for column in BASE_VARIABLES:
        candidates = [
            f"{column}_weather",
            f"{column}_aqi",
            column,
        ]
        source = next(
            (
                candidate
                for candidate in candidates
                if candidate in past_and_current.columns
            ),
            None,
        )
        if source is None:
            raise ValueError(
                f"Required input column not found: {column}"
            )
        df[column] = pd.to_numeric(
            past_and_current[source],
            errors="raise",
        )
    additional_numeric = [
        "wind_direction_10m",
        "precipitation_probability",
        "uv_index",
    ]
    for column in additional_numeric:
        candidates = [
            f"{column}_weather",
            column,
        ]
        source = next(
            (
                candidate
                for candidate in candidates
                if candidate in past_and_current.columns
            ),
            None,
        )
        if source is None:
            raise ValueError(
                f"Required input column not found: {column}"
            )
        df[column] = pd.to_numeric(
            past_and_current[source],
            errors="raise",
        )
    numeric_columns = BASE_VARIABLES + additional_numeric
    if df[numeric_columns].isna().any().any():
        missing = df[numeric_columns].columns[
            df[numeric_columns].isna().any()
        ].tolist()
        raise ValueError(
            f"Missing numeric input values: {missing}"
        )
    if not np.isfinite(
        df[numeric_columns].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite numeric input values detected."
        )
    if not df["precipitation_probability"].between(0, 100).all():
        raise ValueError(
            "Precipitation probability must be between 0 and 100."
        )
    if (df["uv_index"] < 0).any():
        raise ValueError("UV Index cannot be negative.")
    # ==================================================
    # 6. WIND DIRECTION ENCODING
    # ==================================================
    wind_radians = np.deg2rad(
        df["wind_direction_10m"]
    )
    df["wind_direction_sin"] = np.sin(wind_radians)
    df["wind_direction_cos"] = np.cos(wind_radians)
    # ==================================================
    # 7. BUILD FEATURES USING HISTORICAL LOGIC
    # ==================================================
    features = pd.DataFrame(index=df.index)
    features["forecast_origin_time"] = df["time"]
    # Current predictors.
    for column in PREDICTOR_VARIABLES:
        features[column] = df[column]
    # Lag features.
    for column in PREDICTOR_VARIABLES:
        for lag in LAG_HOURS:
            name = f"{column}_lag_{lag}h"
            features[name] = df[column].shift(lag)
    # Rolling statistics.
    for column in PREDICTOR_VARIABLES:
        for window in ROLLING_WINDOWS:
            rolling = df[column].rolling(
                window=window,
                min_periods=window,
            )
            features[
                f"{column}_rolling_mean_{window}h"
            ] = rolling.mean()
            features[
                f"{column}_rolling_std_{window}h"
            ] = rolling.std()
    # Calendar features.
    time = df["time"]
    features["hour"] = time.dt.hour
    features["day_of_week"] = time.dt.dayofweek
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
    # ==================================================
    # 8. LOAD MODEL FEATURE METADATA
    # ==================================================
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found: {METADATA_PATH}"
        )
    with METADATA_PATH.open("r", encoding="utf-8") as file:
        metadata = json.load(file)
    feature_sets = metadata["feature_sets"]
    full_columns = feature_sets[
        "full_retrospective"
    ]["feature_columns"]
    calendar_columns = feature_sets[
        "calendar_only"
    ]["feature_columns"]
    generated_columns = [
        column
        for column in features.columns
        if column != "forecast_origin_time"
    ]
    if generated_columns != full_columns:
        raise ValueError(
            "Generated full feature order does not match model metadata.\n"
            f"Generated count: {len(generated_columns)}\n"
            f"Expected count: {len(full_columns)}"
        )
    if calendar_columns != CALENDAR_FEATURES:
        raise ValueError(
            "Calendar feature order does not match model metadata."
        )
    if len(full_columns) != 235:
        raise ValueError(
            f"Expected 235 full features, found {len(full_columns)}"
        )
    if len(calendar_columns) != 11:
        raise ValueError(
            f"Expected 11 calendar features, found {len(calendar_columns)}"
        )
    # ==================================================
    # 9. EXTRACT AND VALIDATE CURRENT FEATURE ROW
    # ==================================================
    live_row = features.iloc[[-1]].copy()
    if live_row["forecast_origin_time"].iloc[0] != forecast_origin:
        raise ValueError(
            "Extracted feature row has an incorrect forecast origin."
        )
    full_values = live_row[full_columns].to_numpy(dtype=float)
    if not np.isfinite(full_values).all():
        raise ValueError(
            "Generated live features contain missing or non-finite values."
        )
    if live_row[calendar_columns].isna().any().any():
        raise ValueError(
            "Calendar feature values are incomplete."
        )
    # ==================================================
    # 10. SAVE LIVE FEATURE ROW
    # ==================================================
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    live_row.to_csv(
        OUTPUT_PATH,
        index=False,
    )
    # Read back and verify the saved output.
    saved = pd.read_csv(OUTPUT_PATH)
    if list(saved.columns) != list(live_row.columns):
        raise ValueError(
            "Saved feature file columns do not match generated columns."
        )
    if saved.shape != (1, 236):
        raise ValueError(
            f"Unexpected saved feature shape: {saved.shape}"
        )
    print("\nLIVE FEATURE GENERATION")
    print("=" * 55)
    print("Forecast origin:", forecast_origin)
    print("Input observations:", len(df))
    print("Full retrospective predictors:", len(full_columns))
    print("Calendar-only predictors:", len(calendar_columns))
    print("Saved feature shape:", saved.shape)
    print("Output:", OUTPUT_PATH)
    print("\nSUCCESS: Live feature generation and validation passed.")
    print("No forecasts were generated.")


if __name__ == "__main__":
    main()
