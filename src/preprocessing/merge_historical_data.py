
import pandas as pd

from pathlib import Path
from math import radians, sin, cos, sqrt, atan2


# 1. PROJECT CONFIGURATION

PROJECT_LATITUDE = 25.3876
PROJECT_LONGITUDE = 68.3633
PROJECT_TIMEZONE = "Asia/Karachi"

project_root = Path(__file__).resolve().parents[2]

weather_file = (
    project_root
    / "data/raw/historical/weather/era5_weather_hourly.csv"
)

aqi_file = (
    project_root
    / "data/raw/historical/air_quality/cams_air_quality_hourly.csv"
)

forecast_weather_file = (
    project_root
    / "data/raw/historical/weather/"
    / "historical_forecast_weather_hourly.csv"
)

output_file = (
    project_root
    / "data/processed/historical/"
    / "weather_aqi_historical_merged.csv"
)


# 2. LOAD HISTORICAL DATA

weather_df = pd.read_csv(weather_file)
aqi_df = pd.read_csv(aqi_file)
forecast_weather_df = pd.read_csv(forecast_weather_file)

datasets = [
    (weather_df, "ERA5 weather"),
    (aqi_df, "CAMS air quality"),
    (forecast_weather_df, "Historical Forecast weather"),
]

for df, name in datasets:
    if df.empty:
        raise ValueError(f"{name} dataset is empty.")

print("\nHISTORICAL INPUT DATA")
print("-" * 50)

for df, name in datasets:
    print(f"{name}: {df.shape}")


# 3. VALIDATE REQUIRED COLUMNS

required_columns = [
    "time",
    "time_relation",
    "retrieved_at_utc",
    "source",
    "latitude",
    "longitude",
    "timezone",
]

for df, name in datasets:
    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"{name} missing column: {column}"
            )


# 4. STANDARDIZE TIMESTAMPS

for df, name in datasets:

    df["time"] = pd.to_datetime(
        df["time"],
        utc=True,
        errors="raise",
    ).dt.tz_convert(PROJECT_TIMEZONE)

    if df["time"].isna().any():
        raise ValueError(
            f"{name} contains missing timestamps."
        )


# 5. CHECK DUPLICATES

for df, name in datasets:

    if df["time"].duplicated().any():
        raise ValueError(
            f"Duplicate timestamps found in {name}."
        )


# 6. SORT DATASETS

for df, name in datasets:

    df = df.sort_values(
        "time"
    ).reset_index(drop=True)

    if name == "ERA5 weather":
        weather_df = df

    elif name == "CAMS air quality":
        aqi_df = df

    elif name == "Historical Forecast weather":
        forecast_weather_df = df

# 7. CHECK TIMESTAMP ALIGNMENT

era5_times = pd.Index(weather_df["time"])
cams_times = pd.Index(aqi_df["time"])
forecast_times = pd.Index(forecast_weather_df["time"])

weather_only = era5_times.difference(cams_times)
aqi_only = cams_times.difference(era5_times)

forecast_only = forecast_times.difference(era5_times)
era5_only_forecast = era5_times.difference(forecast_times)

print("\nTIMESTAMP ALIGNMENT")
print("-" * 50)

print("ERA5-only vs CAMS:", len(weather_only))
print("CAMS-only vs ERA5:", len(aqi_only))

print("Forecast-only vs ERA5:", len(forecast_only))
print("ERA5-only vs Forecast:", len(era5_only_forecast))

if (
    len(weather_only) > 0
    or len(aqi_only) > 0
    or len(forecast_only) > 0
    or len(era5_only_forecast) > 0
):
    raise ValueError(
        "Historical timestamp mismatch detected."
    )


# 8. CHECK HOURLY CONTINUITY

for df, name in datasets:

    differences = df["time"].diff().iloc[1:]

    if not differences.eq(
        pd.Timedelta(hours=1)
    ).all():
        raise ValueError(
            f"{name} timestamps are not continuous hourly."
        )


# 9. VALIDATE SOURCE METADATA

metadata_columns = [
    "source",
    "latitude",
    "longitude",
    "timezone",
    "retrieved_at_utc",
]

for df, name in datasets:

    for column in metadata_columns:

        if df[column].nunique(dropna=False) != 1:
            raise ValueError(
                f"{name}: inconsistent metadata in {column}."
            )

    if not df["time_relation"].eq("past").all():
        raise ValueError(
            f"{name}: non-past records detected."
        )

    if not df["timezone"].eq(
        PROJECT_TIMEZONE
    ).all():
        raise ValueError(
            f"{name}: unexpected source timezone."
        )


# 10. VALIDATE FORECAST SOURCE TYPE

if not forecast_weather_df["data_type"].eq(
    "archived_forecast_model_output"
).all():
    raise ValueError(
        "Unexpected historical forecast data type."
    )

if not forecast_weather_df["model_selection"].eq(
    "best_match"
).all():
    raise ValueError(
        "Unexpected historical forecast model selection."
    )


# 11. RENAME SOURCE METADATA

weather_df = weather_df.rename(
    columns={
        "source": "weather_source",
        "latitude": "weather_latitude",
        "longitude": "weather_longitude",
        "timezone": "weather_timezone",
        "retrieved_at_utc": "weather_retrieved_at_utc",
        "time_relation": "weather_time_relation",
    }
)

aqi_df = aqi_df.rename(
    columns={
        "source": "aqi_source",
        "latitude": "aqi_latitude",
        "longitude": "aqi_longitude",
        "timezone": "aqi_timezone",
        "retrieved_at_utc": "aqi_retrieved_at_utc",
        "time_relation": "aqi_time_relation",
    }
)

forecast_weather_df = forecast_weather_df.rename(
    columns={
        "source": "forecast_weather_source",
        "latitude": "forecast_weather_latitude",
        "longitude": "forecast_weather_longitude",
        "timezone": "forecast_weather_timezone",
        "retrieved_at_utc": (
            "forecast_weather_retrieved_at_utc"
        ),
        "time_relation": (
            "forecast_weather_time_relation"
        ),
        "model_selection": (
            "forecast_weather_model_selection"
        ),
        "data_type": "forecast_weather_data_type",
    }
)


# 12. MERGE ALL THREE DATASETS

merged_df = pd.merge(
    weather_df,
    aqi_df,
    on="time",
    how="inner",
    validate="one_to_one",
)

merged_df = pd.merge(
    merged_df,
    forecast_weather_df,
    on="time",
    how="inner",
    validate="one_to_one",
)

merged_df = merged_df.sort_values(
    "time"
).reset_index(drop=True)


# 13. VERIFY HISTORICAL CLASSIFICATION

if not (
    merged_df["weather_time_relation"]
    == merged_df["aqi_time_relation"]
).all():
    raise ValueError(
        "ERA5 and CAMS historical classifications differ."
    )

if not (
    merged_df["weather_time_relation"]
    == merged_df["forecast_weather_time_relation"]
).all():
    raise ValueError(
        "ERA5 and Forecast historical classifications differ."
    )

if not merged_df["weather_time_relation"].eq(
    "past"
).all():
    raise ValueError(
        "Merged dataset contains non-past records."
    )

merged_df = merged_df.drop(
    columns=[
        "aqi_time_relation",
        "forecast_weather_time_relation",
    ]
)


# 14. CALCULATE NATIVE GRID DISTANCES

def calculate_grid_distance(
    latitude_1,
    longitude_1,
    latitude_2,
    longitude_2,
):
    earth_radius_km = 6371

    dlat = radians(latitude_2 - latitude_1)
    dlon = radians(longitude_2 - longitude_1)

    a = (
        sin(dlat / 2) ** 2
        + cos(radians(latitude_1))
        * cos(radians(latitude_2))
        * sin(dlon / 2) ** 2
    )

    return (
        2 * earth_radius_km
        * atan2(sqrt(a), sqrt(1 - a))
    )


weather_lat = merged_df["weather_latitude"].iloc[0]
weather_lon = merged_df["weather_longitude"].iloc[0]

aqi_lat = merged_df["aqi_latitude"].iloc[0]
aqi_lon = merged_df["aqi_longitude"].iloc[0]

forecast_lat = merged_df[
    "forecast_weather_latitude"
].iloc[0]

forecast_lon = merged_df[
    "forecast_weather_longitude"
].iloc[0]


weather_aqi_distance = calculate_grid_distance(
    weather_lat,
    weather_lon,
    aqi_lat,
    aqi_lon,
)

weather_forecast_distance = calculate_grid_distance(
    weather_lat,
    weather_lon,
    forecast_lat,
    forecast_lon,
)

aqi_forecast_distance = calculate_grid_distance(
    aqi_lat,
    aqi_lon,
    forecast_lat,
    forecast_lon,
)


# 15. PRESERVE PROJECT COORDINATES AND GRID DISTANCES

merged_df["project_latitude"] = PROJECT_LATITUDE
merged_df["project_longitude"] = PROJECT_LONGITUDE
merged_df["project_timezone"] = PROJECT_TIMEZONE

merged_df["weather_aqi_grid_distance_km"] = (
    weather_aqi_distance
)

merged_df["weather_forecast_grid_distance_km"] = (
    weather_forecast_distance
)

merged_df["aqi_forecast_grid_distance_km"] = (
    aqi_forecast_distance
)


# 16. FINAL VALIDATION

print("\nHISTORICAL MERGED DATA VALIDATION")
print("-" * 50)

print("ERA5 records:", len(weather_df))
print("CAMS records:", len(aqi_df))
print("Forecast weather records:", len(forecast_weather_df))

print("Merged records:", len(merged_df))
print("Dataset shape:", merged_df.shape)

print("\nTime range:")
print("Start:", merged_df["time"].min())
print("End:", merged_df["time"].max())

print("\nHistorical classification:")
print(
    merged_df["weather_time_relation"].value_counts()
)

print("\nSource information:")

print(
    "ERA5:",
    merged_df["weather_source"].iloc[0],
)

print(
    "CAMS:",
    merged_df["aqi_source"].iloc[0],
)

print(
    "Historical Forecast:",
    merged_df["forecast_weather_source"].iloc[0],
)

print("\nNative grid coordinates:")

print(
    "ERA5:",
    weather_lat,
    weather_lon,
)

print(
    "CAMS:",
    aqi_lat,
    aqi_lon,
)

print(
    "Historical Forecast:",
    forecast_lat,
    forecast_lon,
)

print("\nNative grid distances:")

print(
    "ERA5-CAMS:",
    round(weather_aqi_distance, 2),
    "km",
)

print(
    "ERA5-Forecast:",
    round(weather_forecast_distance, 2),
    "km",
)

print(
    "CAMS-Forecast:",
    round(aqi_forecast_distance, 2),
    "km",
)

print("\nMissing values:")
print(merged_df.isnull().sum())

if merged_df.isnull().any().any():
    raise ValueError(
        "Missing values detected in merged dataset."
    )

if merged_df["time"].duplicated().any():
    raise ValueError(
        "Duplicate timestamps in merged dataset."
    )

expected_rows = len(weather_df)

if len(merged_df) != expected_rows:
    raise ValueError(
        "Merged row count differs from input row count."
    )


# 17. SAVE DATASET SAFELY

output_file.parent.mkdir(
    parents=True,
    exist_ok=True,
)

temporary_file = output_file.with_name(
    output_file.name + ".tmp"
)

try:
    merged_df.to_csv(
        temporary_file,
        index=False,
    )

    temporary_file.replace(output_file)

finally:
    if temporary_file.exists():
        temporary_file.unlink()


# 18. COMPLETION

print("\nFIRST FIVE RECORDS")
print(merged_df.head())

print("\nSaved to:", output_file)

print(
    "\nTHREE-SOURCE HISTORICAL MERGE "
    "COMPLETED SUCCESSFULLY!"
)
