
import requests
import openmeteo_requests
import pandas as pd

from pathlib import Path
from retry_requests import retry

from src.data_collection.collection_utils import (
    prepare_dataset,
    save_dataset,
)


# --------------------------------------------------
# 1. API CLIENT
# --------------------------------------------------

session = requests.Session()

retry_session = retry(
    session,
    retries=5,
    backoff_factor=0.2,
)

openmeteo = openmeteo_requests.Client(
    session=retry_session
)


# --------------------------------------------------
# 2. API CONFIGURATION
# --------------------------------------------------

URL = "https://api.open-meteo.com/v1/forecast"

PARAMS = {
    "latitude": 25.3876,
    "longitude": 68.3633,

    "hourly": [
        "temperature_2m",
        "relative_humidity_2m",
        "precipitation_probability",
        "precipitation",
        "uv_index",
        "wind_speed_10m",
        "wind_direction_10m",
        "surface_pressure",
        "cloud_cover",
    ],

    "timezone": "Asia/Karachi",
    "forecast_hours": 24,
    "past_hours": 168,
    "cell_selection": "land",
}


# --------------------------------------------------
# 3. API REQUEST
# --------------------------------------------------

print("Requesting weather data...")

responses = openmeteo.weather_api(
    URL,
    params=PARAMS,
)

if not responses:
    raise ValueError("Weather API returned no responses.")

response = responses[0]

print("Weather API connected successfully!")

latitude = response.Latitude()
longitude = response.Longitude()
timezone_name = response.Timezone().decode("utf-8")

print("Latitude:", latitude)
print("Longitude:", longitude)
print("Timezone:", timezone_name)


# --------------------------------------------------
# 4. EXTRACT HOURLY DATA
# --------------------------------------------------

hourly = response.Hourly()

if hourly is None:
    raise ValueError("Weather API returned no hourly data.")

variables = PARAMS["hourly"]

hourly_data = {
    "time": pd.date_range(
        start=pd.to_datetime(
            hourly.Time(),
            unit="s",
            utc=True,
        ),
        end=pd.to_datetime(
            hourly.TimeEnd(),
            unit="s",
            utc=True,
        ),
        freq=pd.Timedelta(
            seconds=hourly.Interval()
        ),
        inclusive="left",
    ).tz_convert(timezone_name)
}

for index, variable in enumerate(variables):

    hourly_data[variable] = (
        hourly.Variables(index).ValuesAsNumpy()
    )


# --------------------------------------------------
# 5. CREATE DATAFRAME
# --------------------------------------------------

weather_df = pd.DataFrame(hourly_data)

print("\nRaw weather shape:", weather_df.shape)


# --------------------------------------------------
# 6. VALIDATE AND ATTACH METADATA
# --------------------------------------------------

weather_df, retrieved_at = prepare_dataset(
    df=weather_df,
    source="open_meteo_weather",
    latitude=latitude,
    longitude=longitude,
    timezone_name=timezone_name,
)


# --------------------------------------------------
# 7. SAVE LATEST DATA AND SNAPSHOT
# --------------------------------------------------

project_root = Path(__file__).resolve().parents[2]

save_dataset(
    df=weather_df,
    project_root=project_root,
    source="open_meteo_weather",
    latest_filename="weather_hourly_raw.csv",
    retrieved_at=retrieved_at,
)


# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\nFirst five records:")
print(weather_df.head())

print("\nFinal dataset shape:", weather_df.shape)

print("\nWeather collection completed successfully!")
