
import pandas as pd
import numpy as np
from pathlib import Path


# ==================================================
# 1. PROJECT PATHS
# ==================================================

project_root = Path(__file__).resolve().parents[2]

input_file = (
    project_root
    / "data"
    / "processed"
    / "weather_aqi_merged.csv"
)

output_folder = project_root / "data" / "processed"
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "weather_aqi_features.csv"


# ==================================================
# 2. LOAD DATA
# ==================================================

df = pd.read_csv(input_file)

# Convert timestamp to local timezone
df["time"] = (
    pd.to_datetime(df["time"], utc=True)
    .dt.tz_convert("Asia/Karachi")
)

df = df.sort_values("time").reset_index(drop=True)

print("\nOriginal dataset shape:", df.shape)


# ==================================================
# 3. TIME-BASED FEATURES
# ==================================================

# Extract time components
df["hour"] = df["time"].dt.hour

df["day_of_week"] = df["time"].dt.day_of_week

df["day_of_month"] = df["time"].dt.day

df["month"] = df["time"].dt.month

df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)


# ==================================================
# 4. CYCLICAL TIME FEATURES
# ==================================================

# Hour repeats every 24 hours
df["hour_sin"] = np.sin(
    2 * np.pi * df["hour"] / 24
)

df["hour_cos"] = np.cos(
    2 * np.pi * df["hour"] / 24
)


# Day of week repeats every 7 days
df["day_sin"] = np.sin(
    2 * np.pi * df["day_of_week"] / 7
)

df["day_cos"] = np.cos(
    2 * np.pi * df["day_of_week"] / 7
)


# Month repeats every 12 months
df["month_sin"] = np.sin(
    2 * np.pi * (df["month"] - 1) / 12
)

df["month_cos"] = np.cos(
    2 * np.pi * (df["month"] - 1) / 12
)


# ==================================================
# 5. WIND DIRECTION FEATURES
# ==================================================

# Convert degrees to radians
wind_radians = np.deg2rad(
    df["wind_direction_10m"]
)

# Encode circular wind direction
df["wind_direction_sin"] = np.sin(
    wind_radians
)

df["wind_direction_cos"] = np.cos(
    wind_radians
)


# ==================================================
# 6. DATA VALIDATION
# ==================================================

# Check duplicate timestamps
if df["time"].duplicated().any():
    raise ValueError("Duplicate timestamps detected.")

# Check missing values in generated features
new_features = [
    "hour",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "month_sin",
    "month_cos",
    "wind_direction_sin",
    "wind_direction_cos"
]

missing_features = df[new_features].isnull().sum()

print("\nMissing values in generated features:")
print(missing_features)


# ==================================================
# 7. SAVE FEATURE DATASET
# ==================================================

df.to_csv(
    output_file,
    index=False
)

print("\nFeature engineering completed.")

print("Original columns:", 18)
print("New features:", len(new_features))
print("Final dataset shape:", df.shape)

print("\nGenerated features:")
print(new_features)

print("\nSaved at:", output_file)
