
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Find project directory
project_root = Path(__file__).resolve().parents[2]

# Load processed dataset
input_file = (
    project_root
    / "data"
    / "processed"
    / "weather_aqi_merged.csv"
)

df = pd.read_csv(input_file)

# Convert timestamps
df["time"] = pd.to_datetime(
    df["time"], utc=True
).dt.tz_convert("Asia/Karachi")

# Sort by time
df = df.sort_values("time")

# Create output directory
output_folder = project_root / "reports"
output_folder.mkdir(parents=True, exist_ok=True)

# Create three time-series charts
fig, axes = plt.subplots(
    nrows=3,
    ncols=1,
    figsize=(14, 12),
    sharex=True
)

# Temperature
axes[0].plot(
    df["time"],
    df["temperature_2m"],
    label="Temperature",
)

axes[0].set_title("Hourly Temperature in Hyderabad")
axes[0].set_ylabel("Temperature (°C)")
axes[0].grid(True)
axes[0].legend()

# US AQI
axes[1].plot(
    df["time"],
    df["us_aqi"],
    label="US AQI",
)

axes[1].set_title("Hourly US AQI in Hyderabad")
axes[1].set_ylabel("US AQI")
axes[1].grid(True)
axes[1].legend()

# PM2.5
axes[2].plot(
    df["time"],
    df["pm2_5"],
    label="PM2.5",
)

axes[2].set_title("Hourly PM2.5 in Hyderabad")
axes[2].set_ylabel("PM2.5 (µg/m³)")
axes[2].set_xlabel("Date and Time")
axes[2].grid(True)
axes[2].legend()

# Improve layout
plt.tight_layout()

# Save chart
output_file = output_folder / "timeseries_analysis.png"

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Time-series analysis completed.")
print("Chart saved at:", output_file)
