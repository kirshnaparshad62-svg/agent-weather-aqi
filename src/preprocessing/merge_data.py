
import pandas as pd

from pathlib import Path
from math import radians, sin, cos, sqrt, atan2


# 1. PROJECT CONFIGURATION

PROJECT_LATITUDE = 25.3876
PROJECT_LONGITUDE = 68.3633
PROJECT_TIMEZONE = "Asia/Karachi"

project_root = Path(__file__).resolve().parents[2]

weather_file = project_root / "data/raw/weather_hourly_raw.csv"
aqi_file = project_root / "data/raw/air_quality_hourly_raw.csv"

output_file = project_root / "data/processed/weather_aqi_merged.csv"


# 2. LOAD DATA

weather_df = pd.read_csv(weather_file)
aqi_df = pd.read_csv(aqi_file)

if weather_df.empty or aqi_df.empty:
    raise ValueError("One or both input datasets are empty.")

print("\nINPUT DATA")
print("Weather:", weather_df.shape)
print("Air quality:", aqi_df.shape)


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

for column in required_columns:
    if column not in weather_df.columns:
        raise ValueError(f"Weather missing column: {column}")

    if column not in aqi_df.columns:
        raise ValueError(f"AQI missing column: {column}")


# 4. STANDARDIZE TIMESTAMPS

weather_df["time"] = pd.to_datetime(
    weather_df["time"],
    utc=True,
    errors="raise",
).dt.tz_convert(PROJECT_TIMEZONE)

aqi_df["time"] = pd.to_datetime(
    aqi_df["time"],
    utc=True,
    errors="raise",
).dt.tz_convert(PROJECT_TIMEZONE)

if weather_df["time"].isna().any():
    raise ValueError("Weather timestamps contain missing values.")

if aqi_df["time"].isna().any():
    raise ValueError("AQI timestamps contain missing values.")


# 5. CHECK DUPLICATES

if weather_df["time"].duplicated().any():
    raise ValueError("Duplicate weather timestamps found.")

if aqi_df["time"].duplicated().any():
    raise ValueError("Duplicate AQI timestamps found.")


# 6. CHECK TIMESTAMP ALIGNMENT

weather_times = pd.Index(weather_df["time"])
aqi_times = pd.Index(aqi_df["time"])

weather_only = weather_times.difference(aqi_times)
aqi_only = aqi_times.difference(weather_times)

print("\nTIMESTAMP ALIGNMENT")
print("Weather-only timestamps:", len(weather_only))
print("AQI-only timestamps:", len(aqi_only))

if len(weather_only) > 0 or len(aqi_only) > 0:
    raise ValueError(
        "Timestamp mismatch detected. Merge stopped."
    )

# Both sources must have the same chronological coverage.
weather_df = weather_df.sort_values("time").reset_index(drop=True)
aqi_df = aqi_df.sort_values("time").reset_index(drop=True)

if not weather_df["time"].diff().iloc[1:].eq(
    pd.Timedelta(hours=1)
).all():
    raise ValueError("Weather timestamps are not continuous hourly.")

if not aqi_df["time"].diff().iloc[1:].eq(
    pd.Timedelta(hours=1)
).all():
    raise ValueError("AQI timestamps are not continuous hourly.")


# 7. VALIDATE SOURCE METADATA

metadata_columns = [
    "source",
    "latitude",
    "longitude",
    "timezone",
    "retrieved_at_utc",
]

for df, name in [
    (weather_df, "Weather"),
    (aqi_df, "AQI"),
]:
    for column in metadata_columns:
        if df[column].nunique(dropna=False) != 1:
            raise ValueError(
                f"{name}: inconsistent metadata in {column}."
            )


# 8. RENAME METADATA TO PREVENT COLLISIONS

weather_df = weather_df.rename(
    columns={
        "source": "weather_source",
        "latitude": "weather_latitude",
        "longitude": "weather_longitude",
        "timezone": "weather_timezone",
        "retrieved_at_utc": "weather_retrieved_at_utc",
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


# 9. MERGE DATASETS

merged_df = pd.merge(
    weather_df,
    aqi_df,
    on="time",
    how="inner",
    validate="one_to_one",
)

merged_df = merged_df.sort_values("time").reset_index(drop=True)


# 10. VERIFY TIME CLASSIFICATION

if not (
    merged_df["time_relation"]
    == merged_df["aqi_time_relation"]
).all():
    raise ValueError(
        "Weather and AQI time classifications differ."
    )

merged_df = merged_df.drop(columns=["aqi_time_relation"])


# 11. CALCULATE DISTANCE BETWEEN NATIVE GRID CELLS

lat1 = merged_df["weather_latitude"].iloc[0]
lon1 = merged_df["weather_longitude"].iloc[0]

lat2 = merged_df["aqi_latitude"].iloc[0]
lon2 = merged_df["aqi_longitude"].iloc[0]

earth_radius_km = 6371

dlat = radians(lat2 - lat1)
dlon = radians(lon2 - lon1)

a = (
    sin(dlat / 2) ** 2
    + cos(radians(lat1))
    * cos(radians(lat2))
    * sin(dlon / 2) ** 2
)

grid_distance_km = (
    2 * earth_radius_km
    * atan2(sqrt(a), sqrt(1 - a))
)

# Keep project reference coordinates separate from native grids.
merged_df["project_latitude"] = PROJECT_LATITUDE
merged_df["project_longitude"] = PROJECT_LONGITUDE
merged_df["project_timezone"] = PROJECT_TIMEZONE
merged_df["grid_distance_km"] = grid_distance_km


# 12. FINAL VALIDATION

print("\nMERGED DATASET VALIDATION")
print("-" * 45)

print("Weather records:", len(weather_df))
print("AQI records:", len(aqi_df))
print("Merged records:", len(merged_df))
print("Dataset shape:", merged_df.shape)

print("\nTime range:")
print("Start:", merged_df["time"].min())
print("End:", merged_df["time"].max())

print("\nTime classification:")
print(merged_df["time_relation"].value_counts())

print("\nNative grid distance:", round(grid_distance_km, 2), "km")

print("\nMissing values:")
print(merged_df.isnull().sum())

if merged_df.isnull().any().any():
    raise ValueError("Missing values detected in merged dataset.")

if merged_df["time"].duplicated().any():
    raise ValueError("Duplicate timestamps in merged dataset.")

print("\nColumns:")
print(merged_df.columns.tolist())


# 13. SAVE DATASET SAFELY

output_file.parent.mkdir(parents=True, exist_ok=True)

temporary_file = output_file.with_name(
    output_file.name + ".tmp"
)

try:
    merged_df.to_csv(temporary_file, index=False)
    temporary_file.replace(output_file)

finally:
    if temporary_file.exists():
        temporary_file.unlink()


# 14. COMPLETION

print("\nFirst five records:")
print(merged_df.head())

print("\nSaved to:", output_file)
print("\nMERGE COMPLETED SUCCESSFULLY!")
