
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


# 1. PROJECT CONFIGURATION

PROJECT_LATITUDE = 25.3876
PROJECT_LONGITUDE = 68.3633
PROJECT_TIMEZONE = "Asia/Karachi"

START_DATE = "2025-12-01"
END_DATE = "2026-12-05"

API_URL = (
    "https://historical-forecast-api.open-meteo.com/v1/forecast"
)

HOURLY_VARIABLES = [
    "precipitation_probability",
    "uv_index",
]

SOURCE_NAME = "open_meteo_historical_forecast_api"

project_root = Path(__file__).resolve().parents[2]

output_file = (
    project_root
    / "data/raw/historical/weather/"
    / "historical_forecast_weather_hourly.csv"
)


# 2. CREATE HTTP SESSION WITH RETRIES

session = requests.Session()

retry_strategy = Retry(
    total=5,
    connect=5,
    read=5,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"],
)

adapter = HTTPAdapter(max_retries=retry_strategy)

session.mount("https://", adapter)
session.mount("http://", adapter)


# 3. VALIDATE CONFIGURATION

if START_DATE > END_DATE:
    raise ValueError("START_DATE cannot be after END_DATE.")

local_today = datetime.now(
    ZoneInfo(PROJECT_TIMEZONE)
).date()

if pd.Timestamp(END_DATE).date() > local_today:
    raise ValueError(
        "END_DATE cannot be in the future. "
        "Choose a date that has already passed."
    )


# 4. PREPARE API PARAMETERS

params = {
    "latitude": PROJECT_LATITUDE,
    "longitude": PROJECT_LONGITUDE,
    "start_date": START_DATE,
    "end_date": END_DATE,
    "hourly": ",".join(HOURLY_VARIABLES),
    "timezone": PROJECT_TIMEZONE,
    "timeformat": "iso8601",
}


# 5. FETCH HISTORICAL FORECAST DATA

print("\nFETCHING HISTORICAL FORECAST WEATHER DATA")
print("-" * 50)

print("Source:", SOURCE_NAME)
print("Location:", PROJECT_LATITUDE, PROJECT_LONGITUDE)
print("Start date:", START_DATE)
print("End date:", END_DATE)
print("Timezone:", PROJECT_TIMEZONE)

try:
    response = session.get(
        API_URL,
        params=params,
        timeout=(15, 120),
    )

    response.raise_for_status()

    response_data = response.json()

except requests.RequestException as error:
    raise RuntimeError(
        f"Historical Forecast API request failed: {error}"
    ) from error

except ValueError as error:
    raise RuntimeError(
        "API returned an invalid JSON response."
    ) from error


# 6. VALIDATE API RESPONSE STRUCTURE

if "hourly" not in response_data:
    raise ValueError(
        "API response does not contain hourly data."
    )

hourly_data = response_data["hourly"]

if "time" not in hourly_data:
    raise ValueError(
        "API response does not contain hourly timestamps."
    )

for variable in HOURLY_VARIABLES:
    if variable not in hourly_data:
        raise ValueError(
            f"API response missing variable: {variable}"
        )

df = pd.DataFrame(hourly_data)

if df.empty:
    raise ValueError("API returned an empty dataset.")

print("\nAPI RESPONSE")
print("Records received:", len(df))
print("Columns:", list(df.columns))


# 7. STANDARDIZE TIMESTAMPS

parsed_times = pd.to_datetime(
    df["time"],
    errors="raise",
)

if parsed_times.dt.tz is None:
    df["time"] = parsed_times.dt.tz_localize(
        PROJECT_TIMEZONE
    )
else:
    df["time"] = parsed_times.dt.tz_convert(
        PROJECT_TIMEZONE
    )

if df["time"].isna().any():
    raise ValueError("Missing timestamps detected.")


# 8. SORT AND CHECK DUPLICATES

df = df.sort_values(
    "time"
).reset_index(drop=True)

if df["time"].duplicated().any():
    raise ValueError("Duplicate timestamps detected.")


# 9. CHECK HOURLY CONTINUITY

time_difference = df["time"].diff().iloc[1:]

if not time_difference.eq(
    pd.Timedelta(hours=1)
).all():
    raise ValueError(
        "Timestamps are not continuous hourly."
    )


# 10. VALIDATE VARIABLE VALUES

for variable in HOURLY_VARIABLES:

    df[variable] = pd.to_numeric(
        df[variable],
        errors="coerce",
    )

    if df[variable].isna().any():
        raise ValueError(
            f"Missing or invalid values in {variable}."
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


# 11. CHECK REQUESTED DATE COVERAGE

expected_start = pd.Timestamp(
    START_DATE,
    tz=PROJECT_TIMEZONE,
)

expected_end = (
    pd.Timestamp(
        END_DATE,
        tz=PROJECT_TIMEZONE,
    )
    + pd.Timedelta(hours=23)
)

if df["time"].iloc[0] != expected_start:
    raise ValueError(
        "Returned data does not start at the requested first hour. "
        f"Expected {expected_start}, "
        f"received {df['time'].iloc[0]}."
    )

if df["time"].iloc[-1] != expected_end:
    raise ValueError(
        "Returned data does not end at the requested last hour. "
        f"Expected {expected_end}, "
        f"received {df['time'].iloc[-1]}."
    )


# 12. ADD SOURCE METADATA

retrieved_at_utc = datetime.now(
    timezone.utc
).isoformat()

df["time_relation"] = "past"
df["retrieved_at_utc"] = retrieved_at_utc
df["source"] = SOURCE_NAME
df["latitude"] = response_data.get(
    "latitude",
    PROJECT_LATITUDE,
)
df["longitude"] = response_data.get(
    "longitude",
    PROJECT_LONGITUDE,
)
df["timezone"] = PROJECT_TIMEZONE

df["model_selection"] = "best_match"
df["data_type"] = "archived_forecast_model_output"


# 13. FINAL VALIDATION

print("\nHISTORICAL FORECAST DATA VALIDATION")
print("-" * 50)

print("Dataset shape:", df.shape)

print("\nTime range:")
print("Start:", df["time"].min())
print("End:", df["time"].max())

print("\nMissing values:")
print(df.isnull().sum())

print("\nVariable summary:")
print(
    df[HOURLY_VARIABLES].describe()
)

if df.isnull().any().any():
    raise ValueError(
        "Missing values detected in final dataset."
    )

if df["time"].duplicated().any():
    raise ValueError(
        "Duplicate timestamps detected in final dataset."
    )

if not df["time_relation"].eq("past").all():
    raise ValueError(
        "Non-past records detected."
    )


# 14. SAVE DATASET SAFELY

output_file.parent.mkdir(
    parents=True,
    exist_ok=True,
)

temporary_file = output_file.with_name(
    output_file.name + ".tmp"
)

try:
    df.to_csv(
        temporary_file,
        index=False,
    )

    temporary_file.replace(output_file)

finally:
    if temporary_file.exists():
        temporary_file.unlink()


# 15. COMPLETION

print("\nFIRST FIVE RECORDS")
print(df.head())

print("\nSaved to:", output_file)

print(
    "\nHISTORICAL FORECAST WEATHER "
    "COLLECTION COMPLETED SUCCESSFULLY!"
)
