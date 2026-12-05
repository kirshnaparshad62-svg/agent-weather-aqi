
import openmeteo_requests
import pandas as pd
import requests_cache

from retry_requests import retry
from pathlib import Path


# 1. Setup API client
cache_session = requests_cache.CachedSession(
    ".cache",
    expire_after=3600
)

retry_session = retry(
    cache_session,
    retries=5,
    backoff_factor=0.2
)

openmeteo = openmeteo_requests.Client(
    session=retry_session
)


# 2. API configuration
url = "https://api.open-meteo.com/v1/forecast"

params = {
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
        "cloud_cover"
    ],

    "timezone": "Asia/Karachi",
    "forecast_hours": 24,
    "past_hours": 168,
    "cell_selection": "land"
}


# 3. Send API request
responses = openmeteo.weather_api(url, params=params)

response = responses[0]

print("Weather API connected successfully!")
print("Latitude:", response.Latitude())
print("Longitude:", response.Longitude())
print("Timezone:", response.Timezone().decode("utf-8"))


# 4. Extract hourly data
hourly = response.Hourly()

variables = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation_probability",
    "precipitation",
    "uv_index",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "cloud_cover"
]

hourly_data = {
    "time": pd.date_range(
        start=pd.to_datetime(
            hourly.Time(),
            unit="s",
            utc=True
        ),
        end=pd.to_datetime(
            hourly.TimeEnd(),
            unit="s",
            utc=True
        ),
        freq=pd.Timedelta(seconds=hourly.Interval()),
        inclusive="left"
    ).tz_convert("Asia/Karachi")
}

for index, variable in enumerate(variables):
    hourly_data[variable] = (
        hourly.Variables(index).ValuesAsNumpy()
    )


# 5. Create DataFrame
weather_df = pd.DataFrame(hourly_data)

#  Check dataset quality
print("\n--- DATASET VALIDATION ---")

print("Start time:", weather_df["time"].min())
print("End time:", weather_df["time"].max())

print("\nMissing values:")
print(weather_df.isnull().sum())

print(
    "\nDuplicate timestamps:",
    weather_df["time"].duplicated().sum()
)

print("\nData types:")
print(weather_df.dtypes)

# 6. Save processed data
# Get the project root directory
project_root = Path(__file__).resolve().parents[2]

# Save original API data in raw folder
output_folder = project_root / "data" / "raw"

# Create folder if it does not exist
output_folder.mkdir(parents=True, exist_ok=True)

# Define output CSV file
output_file = output_folder / "weather_hourly_raw.csv"

# Save weather data
weather_df.to_csv(output_file, index=False)

# 7. Display results
print("\nFirst five records:")
print(weather_df.head())

print("\nDataset shape:", weather_df.shape)
print("\nSaved to:", output_file)


