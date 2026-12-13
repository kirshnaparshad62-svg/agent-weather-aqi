
import requests
import pandas as pd

from pathlib import Path
from retry_requests import retry

from src.data_collection.collection_utils import prepare_dataset


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

LATITUDE = 25.3876
LONGITUDE = 68.3633
TIMEZONE = "Asia/Karachi"

START_DATE = "2025-12-01"
END_DATE = "2026-12-05"

EXPECTED_ROWS = 8880


# --------------------------------------------------
# 2. API CONFIGURATION
# --------------------------------------------------

WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"

AQI_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "surface_pressure",
    "cloud_cover",
]

AQI_VARIABLES = [
    "us_aqi",
    "european_aqi",
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
]


# --------------------------------------------------
# 3. HTTP SESSION WITH RETRIES
# --------------------------------------------------

session = retry(
    requests.Session(),
    retries=5,
    backoff_factor=0.5,
)


# --------------------------------------------------
# 4. HISTORICAL DATA VALIDATION
# --------------------------------------------------

def validate_historical_data(
    df,
    variables,
    source,
):
    """Validate completeness and hourly continuity."""

    if len(df) != EXPECTED_ROWS:
        raise ValueError(
            f"{source}: Expected {EXPECTED_ROWS} rows, "
            f"received {len(df)}."
        )

    if df["time"].isna().any():
        raise ValueError(
            f"{source}: Missing timestamps detected."
        )

    if df["time"].duplicated().any():
        raise ValueError(
            f"{source}: Duplicate timestamps detected."
        )

    if not df["time"].is_monotonic_increasing:
        raise ValueError(
            f"{source}: Timestamps are not chronological."
        )

    if df[variables].isna().any().any():
        missing = df[variables].isna().sum()
        raise ValueError(
            f"{source}: Missing values detected:\n{missing}"
        )

    intervals = df["time"].diff().dropna()

    if not intervals.eq(pd.Timedelta(hours=1)).all():
        raise ValueError(
            f"{source}: Hourly continuity validation failed."
        )

    if df["time"].iloc[0] != pd.Timestamp(
        START_DATE, tz=TIMEZONE
    ):
        raise ValueError(
            f"{source}: Unexpected first timestamp."
        )

    expected_last = (
        pd.Timestamp(END_DATE, tz=TIMEZONE)
        + pd.Timedelta(hours=23)
    )

    if df["time"].iloc[-1] != expected_last:
        raise ValueError(
            f"{source}: Unexpected final timestamp."
        )

    print(f"\n{source.upper()} VALIDATION PASSED")
    print("Rows:", len(df))
    print("Variables:", len(variables))
    print("Missing values:", df[variables].isna().sum().sum())
    print("Duplicate timestamps:", df["time"].duplicated().sum())
    print("Hourly continuity: PASS")


# --------------------------------------------------
# 5. HISTORICAL DATA SAVING
# --------------------------------------------------

def save_historical_data(
    df,
    folder_name,
    filename,
    source,
    retrieved_at,
):
    """Save historical CSV and a timestamped snapshot."""

    output_folder = (
        PROJECT_ROOT / "data" / "raw" / "historical"
        / folder_name
    )

    snapshot_folder = output_folder / "snapshots"

    output_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    snapshot_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = retrieved_at.strftime(
        "%Y%m%dT%H%M%S%fZ"
    )

    latest_file = output_folder / filename

    snapshot_file = (
        snapshot_folder
        / f"{source}_{timestamp}.csv"
    )

    # Save snapshot first.
    df.to_csv(snapshot_file, index=False)

    # Update canonical historical dataset.
    temporary_file = latest_file.with_name(
        latest_file.name + ".tmp"
    )

    try:
        df.to_csv(temporary_file, index=False)
        temporary_file.replace(latest_file)
    finally:
        if temporary_file.exists():
            temporary_file.unlink()

    print("\nHistorical snapshot:", snapshot_file)
    print("Historical dataset:", latest_file)


# --------------------------------------------------
# 6. COLLECT HISTORICAL WEATHER
# --------------------------------------------------

def collect_weather():

    print("\n" + "=" * 55)
    print("COLLECTING ERA5 HISTORICAL WEATHER")
    print("=" * 55)

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "models": "era5",
        "timezone": TIMEZONE,
        "hourly": WEATHER_VARIABLES,
    }

    response = session.get(
        WEATHER_URL,
        params=params,
        timeout=180,
    )

    response.raise_for_status()

    data = response.json()

    if "hourly" not in data:
        raise ValueError(
            "ERA5 API returned no hourly data."
        )

    latitude = data["latitude"]
    longitude = data["longitude"]
    timezone_name = data["timezone"]

    if timezone_name != TIMEZONE:
        raise ValueError(
            f"Unexpected ERA5 timezone: {timezone_name}"
        )

    df = pd.DataFrame(data["hourly"])

    # Historical API timestamps are local and timezone-naive.
    df["time"] = (
        pd.to_datetime(df["time"], errors="raise")
        .dt.tz_localize(timezone_name)
    )

    validate_historical_data(
        df,
        WEATHER_VARIABLES,
        "ERA5 weather",
    )

    df, retrieved_at = prepare_dataset(
        df=df,
        source="era5_historical_weather",
        latitude=latitude,
        longitude=longitude,
        timezone_name=timezone_name,
    )

    save_historical_data(
        df=df,
        folder_name="weather",
        filename="era5_weather_hourly.csv",
        source="era5_historical_weather",
        retrieved_at=retrieved_at,
    )

    return df


# --------------------------------------------------
# 7. COLLECT HISTORICAL AIR QUALITY
# --------------------------------------------------

def collect_air_quality():

    print("\n" + "=" * 55)
    print("COLLECTING CAMS HISTORICAL AIR QUALITY")
    print("=" * 55)

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "domains": "cams_global",
        "timezone": TIMEZONE,
        "hourly": AQI_VARIABLES,
    }

    response = session.get(
        AQI_URL,
        params=params,
        timeout=180,
    )

    response.raise_for_status()

    data = response.json()

    if "hourly" not in data:
        raise ValueError(
            "CAMS API returned no hourly data."
        )

    latitude = data["latitude"]
    longitude = data["longitude"]
    timezone_name = data["timezone"]

    if timezone_name != TIMEZONE:
        raise ValueError(
            f"Unexpected CAMS timezone: {timezone_name}"
        )

    df = pd.DataFrame(data["hourly"])

    # Historical API timestamps are local and timezone-naive.
    df["time"] = (
        pd.to_datetime(df["time"], errors="raise")
        .dt.tz_localize(timezone_name)
    )

    validate_historical_data(
        df,
        AQI_VARIABLES,
        "CAMS air quality",
    )

    df, retrieved_at = prepare_dataset(
        df=df,
        source="cams_global_historical_air_quality",
        latitude=latitude,
        longitude=longitude,
        timezone_name=timezone_name,
    )

    save_historical_data(
        df=df,
        folder_name="air_quality",
        filename="cams_air_quality_hourly.csv",
        source="cams_global_historical_air_quality",
        retrieved_at=retrieved_at,
    )

    return df


# --------------------------------------------------
# 8. MAIN PIPELINE
# --------------------------------------------------

if __name__ == "__main__":

    weather_df = collect_weather()

    aqi_df = collect_air_quality()

    print("\n" + "=" * 55)
    print("HISTORICAL COLLECTION COMPLETED")
    print("=" * 55)

    print("Weather shape:", weather_df.shape)
    print("Air quality shape:", aqi_df.shape)

    print("\nHistorical collection successful!")
