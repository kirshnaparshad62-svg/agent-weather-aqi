
import pandas as pd
import numpy as np

from pathlib import Path


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "historical"
    / "weather_aqi_historical_merged.csv"
)

OUTPUT_FOLDER = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "historical"
)

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    OUTPUT_FOLDER
    / "historical_forecasting_features.csv"
)

TIMEZONE = "Asia/Karachi"

FORECAST_HORIZON = 24

LAG_HOURS = [1, 3, 6, 12, 24]

ROLLING_WINDOWS = [3, 6, 12, 24]


# ==================================================
# 2. DEFINE INPUT VARIABLES
# ==================================================

# These variables are used to create predictors.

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


# All ten forecasting targets.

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


# ==================================================
# 3. LOAD HISTORICAL DATA
# ==================================================

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Historical dataset not found: {INPUT_FILE}"
    )

df = pd.read_csv(INPUT_FILE)

if df.empty:
    raise ValueError("Historical dataset is empty.")

print("\nHISTORICAL FORECASTING FEATURE ENGINEERING")
print("-" * 55)

print("Original dataset shape:", df.shape)


# ==================================================
# 4. VALIDATE REQUIRED COLUMNS
# ==================================================

required_columns = [
    "time",
    "wind_direction_10m",
] + BASE_VARIABLES + [
    "precipitation_probability",
    "uv_index",
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )


# ==================================================
# 5. VALIDATE AND STANDARDIZE TIMESTAMPS
# ==================================================

df["time"] = (
    pd.to_datetime(
        df["time"],
        utc=True,
        errors="raise",
    )
    .dt.tz_convert(TIMEZONE)
)

df = (
    df.sort_values("time")
    .reset_index(drop=True)
)

if df["time"].isna().any():
    raise ValueError("Missing timestamps detected.")

if df["time"].duplicated().any():
    raise ValueError("Duplicate timestamps detected.")

time_difference = df["time"].diff().iloc[1:]

if not time_difference.eq(
    pd.Timedelta(hours=1)
).all():
    raise ValueError(
        "Historical data is not continuous hourly."
    )

print("Timestamp validation: PASSED")
print("Historical observations:", len(df))
print("Start:", df["time"].min())
print("End:", df["time"].max())


# ==================================================
# 6. VALIDATE NUMERIC INPUT DATA
# ==================================================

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
        df[column],
        errors="raise",
    )

if df[numeric_columns].isnull().any().any():
    raise ValueError(
        "Missing values found in historical input variables."
    )

if not df["precipitation_probability"].between(
    0, 100
).all():
    raise ValueError(
        "Precipitation probability must be between 0 and 100."
    )

if (df["uv_index"] < 0).any():
    raise ValueError(
        "UV Index cannot contain negative values."
    )


# ==================================================
# 7. CREATE WIND DIRECTION FEATURES
# ==================================================

# Wind direction is circular.
# 0 degrees and 360 degrees represent the same direction.

wind_radians = np.deg2rad(
    df["wind_direction_10m"]
)

df["wind_direction_sin"] = np.sin(
    wind_radians
)

df["wind_direction_cos"] = np.cos(
    wind_radians
)


# ==================================================
# 8. CREATE FORECASTING INPUT FEATURES
# ==================================================

features = pd.DataFrame(index=df.index)

# Forecast origin timestamp.

features["forecast_origin_time"] = df["time"]

# Current measurements used as predictors.
# Archived UV and rain probability are deliberately
# excluded from predictors pending availability audit.

PREDICTOR_VARIABLES = (
    BASE_VARIABLES
    + [
        "wind_direction_sin",
        "wind_direction_cos",
    ]
)

for column in PREDICTOR_VARIABLES:

    features[column] = df[column]


# ==================================================
# 9. CREATE LAG FEATURES
# ==================================================

for column in PREDICTOR_VARIABLES:

    for lag in LAG_HOURS:

        feature_name = (
            f"{column}_lag_{lag}h"
        )

        features[feature_name] = (
            df[column].shift(lag)
        )


# ==================================================
# 10. CREATE ROLLING STATISTICS
# ==================================================

for column in PREDICTOR_VARIABLES:

    for window in ROLLING_WINDOWS:

        rolling = df[column].rolling(
            window=window,
            min_periods=window,
        )

        mean_name = (
            f"{column}_rolling_mean_{window}h"
        )

        std_name = (
            f"{column}_rolling_std_{window}h"
        )

        features[mean_name] = rolling.mean()

        features[std_name] = rolling.std()


# ==================================================
# 11. CREATE CALENDAR FEATURES
# ==================================================

time = df["time"]

features["hour"] = time.dt.hour

features["day_of_week"] = time.dt.dayofweek

features["day_of_month"] = time.dt.day

features["month"] = time.dt.month

features["is_weekend"] = (
    features["day_of_week"] >= 5
).astype(int)


# ==================================================
# 12. CREATE CYCLICAL TIME FEATURES
# ==================================================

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
# 13. CREATE FUTURE TARGETS
# ==================================================

targets = pd.DataFrame(index=df.index)

target_timestamps = pd.DataFrame(index=df.index)

for horizon in range(1, FORECAST_HORIZON + 1):

    target_time_name = (
        f"target_time_h{horizon:02d}"
    )

    target_timestamps[target_time_name] = (
        df["time"].shift(-horizon)
    )

    for column in TARGET_VARIABLES:

        target_name = (
            f"target_{column}_h{horizon:02d}"
        )

        targets[target_name] = (
            df[column].shift(-horizon)
        )


# ==================================================
# 14. COMBINE FEATURES AND TARGETS
# ==================================================

forecast_df = pd.concat(
    [
        features,
        target_timestamps,
        targets,
    ],
    axis=1,
)

original_rows = len(forecast_df)

# Remove rows without complete historical features
# or complete future targets.

forecast_df = forecast_df.dropna().reset_index(
    drop=True
)

removed_rows = (
    original_rows - len(forecast_df)
)

print("\nROW VALIDATION")
print("-" * 55)

print("Original rows:", original_rows)
print("Removed incomplete rows:", removed_rows)
print("Final forecasting rows:", len(forecast_df))


# ==================================================
# 15. VALIDATE FORECAST TARGET TIMESTAMPS
# ==================================================

for horizon in range(1, FORECAST_HORIZON + 1):

    target_time_name = (
        f"target_time_h{horizon:02d}"
    )

    expected_time = (
        forecast_df["forecast_origin_time"]
        + pd.Timedelta(hours=horizon)
    )

    actual_time = pd.to_datetime(
        forecast_df[target_time_name],
        utc=True,
    ).dt.tz_convert(TIMEZONE)

    if not actual_time.reset_index(drop=True).equals(
        expected_time.reset_index(drop=True)
    ):
        raise ValueError(
            f"Target timestamp mismatch at horizon {horizon}."
        )

print("Future target alignment: PASSED")


# ==================================================
# 16. VALIDATE FEATURE AND TARGET COMPLETENESS
# ==================================================

feature_columns = (
    features.columns.drop(
        "forecast_origin_time"
    ).tolist()
)

target_columns = targets.columns.tolist()

if forecast_df[feature_columns].isnull().any().any():
    raise ValueError(
        "Missing values found in forecasting features."
    )

if forecast_df[target_columns].isnull().any().any():
    raise ValueError(
        "Missing values found in future targets."
    )

if forecast_df["forecast_origin_time"].duplicated().any():
    raise ValueError(
        "Duplicate forecast origins detected."
    )

print("Feature completeness: PASSED")
print("Target completeness: PASSED")


# ==================================================
# 17. VALIDATE FORECASTING STRUCTURE
# ==================================================

expected_feature_columns = 235

expected_target_columns = (
    len(TARGET_VARIABLES)
    * FORECAST_HORIZON
)

if len(feature_columns) != expected_feature_columns:
    raise ValueError(
        f"Expected {expected_feature_columns} feature columns, "
        f"found {len(feature_columns)}."
    )

if len(target_columns) != expected_target_columns:
    raise ValueError(
        f"Expected {expected_target_columns} target columns, "
        f"found {len(target_columns)}."
    )

if len(forecast_df) == 0:
    raise ValueError(
        "No valid forecasting records were generated."
    )

# Check that archived forecast variables are not
# accidentally included as predictor columns.

for column in [
    "precipitation_probability",
    "uv_index",
]:
    if column in PREDICTOR_VARIABLES:
        raise ValueError(
            f"{column} should not be a predictor."
        )

print("\nFORECASTING DATASET SUMMARY")
print("-" * 55)

print("Forecast horizon:", FORECAST_HORIZON, "hours")
print("Predictor variables:", len(PREDICTOR_VARIABLES))
print("Feature columns:", len(feature_columns))
print("Target variables:", len(TARGET_VARIABLES))
print("Target value columns:", len(target_columns))
print("Target timestamp columns:", FORECAST_HORIZON)
print("Final dataset shape:", forecast_df.shape)

print("\nForecast origin range:")
print(forecast_df["forecast_origin_time"].min())
print("to")
print(forecast_df["forecast_origin_time"].max())


# ==================================================
# 18. SAVE FORECASTING DATASET
# ==================================================

temporary_file = OUTPUT_FILE.with_name(
    OUTPUT_FILE.name + ".tmp"
)

try:

    forecast_df.to_csv(
        temporary_file,
        index=False,
    )

    temporary_file.replace(OUTPUT_FILE)

finally:

    if temporary_file.exists():
        temporary_file.unlink()


# ==================================================
# 19. DISPLAY SAMPLE
# ==================================================

print("\nSAMPLE FORECASTING RECORD")
print("-" * 55)

print(
    forecast_df[
        [
            "forecast_origin_time",
            "temperature_2m",
            "temperature_2m_lag_1h",
            "temperature_2m_rolling_mean_24h",
            "target_temperature_2m_h01",
            "target_temperature_2m_h24",
            "target_us_aqi_h01",
            "target_us_aqi_h24",
            "target_precipitation_probability_h01",
            "target_precipitation_probability_h24",
            "target_uv_index_h01",
            "target_uv_index_h24",
        ]
    ].head()
)

print("\nSaved dataset:", OUTPUT_FILE)

print("\nHISTORICAL FEATURE ENGINEERING COMPLETED!")
