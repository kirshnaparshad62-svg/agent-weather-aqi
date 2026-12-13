
import pandas as pd
from pathlib import Path

# Find project directory
project_root = Path(__file__).resolve().parents[2]

# Load merged dataset
input_file = (
    project_root
    / "data"
    / "processed"
    / "weather_aqi_merged.csv"
)

df = pd.read_csv(input_file)

# Display dataset information
print("\n--- DATASET OVERVIEW ---")

print("Dataset shape:", df.shape)
print("Total rows:", len(df))
print("Total columns:", len(df.columns))

# Convert timestamp
df["time"] = pd.to_datetime(df["time"])

# Display data types
print("\n--- DATA TYPES ---")
print(df.dtypes)

# Statistical summary
print("\n--- STATISTICAL SUMMARY ---")
print(df.describe().T.to_string())

# Check missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Check duplicate records
print("\n--- DUPLICATE RECORDS ---")
print("Total duplicates:", df.duplicated().sum())

# Check unique values
print("\n--- UNIQUE VALUES ---")
print(df.nunique())


# Check constant numerical columns
print("\n--- CONSTANT COLUMNS ---")

numeric_columns = df.select_dtypes(
    include="number"
).columns

constant_columns = [
    col for col in numeric_columns
    if df[col].nunique() == 1
]

for col in constant_columns:
    print(col, "=", df[col].iloc[0])

if not constant_columns:
    print("No constant columns found.")

# Check important variable ranges
print("\n--- DOMAIN VALIDATION ---")

range_checks = {
    "relative_humidity_2m": (0, 100),
    "precipitation_probability": (0, 100),
    "cloud_cover": (0, 100),
    "wind_direction_10m": (0, 360)
}

for col, (lower, upper) in range_checks.items():

    invalid = df[
        (df[col] < lower) |
        (df[col] > upper)
    ]

    print(
        f"{col}:",
        len(invalid),
        "invalid observations"
    )

# Check negative measurements
print("\n--- NEGATIVE VALUE CHECK ---")

non_negative_columns = [
    "precipitation",
    "uv_index",
    "wind_speed_10m",
    "us_aqi",
    "european_aqi",
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone"
]

for col in non_negative_columns:

    negative_count = (df[col] < 0).sum()

    print(col, ":", negative_count)


print("\nData quality analysis completed.")
