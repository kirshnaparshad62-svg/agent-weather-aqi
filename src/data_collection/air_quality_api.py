
import requests
import pandas as pd
from pathlib import Path

# Open-Meteo Air Quality API
URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

# Hyderabad, Sindh, Pakistan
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
        "ozone"
    ],

    "timezone": "Asia/Karachi",
    "past_hours": 168,
    "forecast_hours": 24,
    "cell_selection": "land"
}

# Send API request
response = requests.get(
    URL,
    params=PARAMS,
    timeout=30
)

# Check for HTTP errors
response.raise_for_status()

# Convert response into JSON
data = response.json()

# Check API response
if "hourly" not in data:
    raise ValueError("Hourly air quality data not found.")

hourly_data = data["hourly"]

# Create DataFrame
aqi_df = pd.DataFrame(hourly_data)

# Convert time column to datetime
aqi_df["time"] = (
    pd.to_datetime(aqi_df["time"])
    .dt.tz_localize("Asia/Karachi")
)

# Dataset validation
print("\n--- AIR QUALITY DATA VALIDATION ---")

print("Latitude:", data.get("latitude"))
print("Longitude:", data.get("longitude"))
print("Timezone:", data.get("timezone"))

print("\nDataset shape:", aqi_df.shape)

print("\nStart time:", aqi_df["time"].min())
print("End time:", aqi_df["time"].max())

print("\nMissing values:")
print(aqi_df.isnull().sum())

print(
    "\nDuplicate timestamps:",
    aqi_df["time"].duplicated().sum()
)

print("\nTime intervals:")
print(aqi_df["time"].diff().value_counts().head())

# Save raw API data
project_root = Path(__file__).resolve().parents[2]

output_folder = project_root / "data" / "raw"
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "air_quality_hourly_raw.csv"

aqi_df.to_csv(output_file, index=False)

print("\nFirst five records:")
print(aqi_df.head())

print("\nSaved to:", output_file)
