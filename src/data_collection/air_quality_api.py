
import requests
import pandas as pd

from pathlib import Path
from retry_requests import retry

from src.data_collection.collection_utils import (
    prepare_dataset,
    save_dataset,
)


# --------------------------------------------------
# 1. API CONFIGURATION
# --------------------------------------------------

URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

PARAMS = {
    "latitude": 25.3876,
    "longitude": 68.3633,

    "hourly": [
        "us_aqi",
        "european_aqi",
        "pm2_5",
        "pm10",
        "carbon_monoxide",
        "nitrogen_dioxide",
        "sulphur_dioxide",
        "ozone",
    ],

    "timezone": "Asia/Karachi",
    "past_hours": 168,
    "forecast_hours": 24,
    "cell_selection": "land",
}


# --------------------------------------------------
# 2. HTTP SESSION WITH RETRIES
# --------------------------------------------------

session = retry(
    requests.Session(),
    retries=5,
    backoff_factor=0.2,
)


# --------------------------------------------------
# 3. API REQUEST
# --------------------------------------------------

print("Requesting air quality data...")

response = session.get(
    URL,
    params=PARAMS,
    timeout=30,
)

response.raise_for_status()

data = response.json()

if "hourly" not in data:
    raise ValueError(
        "Air Quality API returned no hourly data."
    )

print("Air Quality API connected successfully!")


# --------------------------------------------------
# 4. EXTRACT API METADATA
# --------------------------------------------------

latitude = data.get("latitude")
longitude = data.get("longitude")
timezone_name = data.get("timezone")

if latitude is None or longitude is None:
    raise ValueError("API response is missing coordinates.")

if not timezone_name:
    raise ValueError("API response is missing timezone.")

print("Latitude:", latitude)
print("Longitude:", longitude)
print("Timezone:", timezone_name)


# --------------------------------------------------
# 5. CREATE DATAFRAME
# --------------------------------------------------

aqi_df = pd.DataFrame(data["hourly"])

if "time" not in aqi_df.columns:
    raise ValueError("AQI response is missing timestamps.")

# API timestamps are local timezone-naive strings.
aqi_df["time"] = (
    pd.to_datetime(
        aqi_df["time"],
        errors="raise",
    )
    .dt.tz_localize(timezone_name)
)

print("\nRaw AQI shape:", aqi_df.shape)


# --------------------------------------------------
# 6. VALIDATE AND ATTACH METADATA
# --------------------------------------------------

aqi_df, retrieved_at = prepare_dataset(
    df=aqi_df,
    source="open_meteo_air_quality",
    latitude=latitude,
    longitude=longitude,
    timezone_name=timezone_name,
)


# --------------------------------------------------
# 7. SAVE LATEST DATA AND SNAPSHOT
# --------------------------------------------------

project_root = Path(__file__).resolve().parents[2]

save_dataset(
    df=aqi_df,
    project_root=project_root,
    source="open_meteo_air_quality",
    latest_filename="air_quality_hourly_raw.csv",
    retrieved_at=retrieved_at,
)


# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\nFirst five records:")
print(aqi_df.head())

print("\nFinal dataset shape:", aqi_df.shape)

print("\nAir quality collection completed successfully!")
