
import pandas as pd

from pathlib import Path


# 1. PROJECT PATHS

project_root = Path(__file__).resolve().parents[2]

input_file = (
    project_root
    / "data/processed/historical/weather_aqi_historical_merged.csv"
)

output_folder = project_root / "reports/historical"
output_folder.mkdir(parents=True, exist_ok=True)

quality_report_file = output_folder / "historical_quality_report.csv"


# 2. LOAD DATA

df = pd.read_csv(input_file)

if df.empty:
    raise ValueError("Historical dataset is empty.")

df["time"] = pd.to_datetime(
    df["time"],
    utc=True,
    errors="raise",
)

df = df.sort_values("time").reset_index(drop=True)

print("\nHISTORICAL DATASET OVERVIEW")
print("-" * 45)

print("Shape:", df.shape)
print("Records:", len(df))
print("Columns:", len(df.columns))
print("Start:", df["time"].min())
print("End:", df["time"].max())


# 3. MISSING VALUES

print("\nMISSING VALUES")
print("-" * 45)

missing = df.isnull().sum()

print(missing[missing > 0])

if missing.sum() == 0:
    print("No missing values found.")


# 4. DUPLICATE AND TIMESTAMP CHECKS

print("\nTIMESTAMP VALIDATION")
print("-" * 45)

duplicate_timestamps = df["time"].duplicated().sum()

print("Duplicate timestamps:", duplicate_timestamps)

hourly_differences = df["time"].diff().iloc[1:]

non_hourly_intervals = (
    hourly_differences != pd.Timedelta(hours=1)
).sum()

print("Non-hourly intervals:", non_hourly_intervals)

if duplicate_timestamps > 0:
    raise ValueError("Duplicate timestamps detected.")

if non_hourly_intervals > 0:
    raise ValueError("Hourly continuity check failed.")


# 5. NUMERIC COLUMN ANALYSIS

numeric_columns = df.select_dtypes(
    include="number"
).columns.tolist()

# Exclude location and metadata from feature analysis.

metadata_columns = [
    "weather_latitude",
    "weather_longitude",
    "aqi_latitude",
    "aqi_longitude",
    "project_latitude",
    "project_longitude",
    "grid_distance_km",
]

analysis_columns = [
    column
    for column in numeric_columns
    if column not in metadata_columns
]

numeric_df = df[analysis_columns]


# 6. CONSTANT AND NEAR-CONSTANT VARIABLES

print("\nCONSTANT VARIABLES")
print("-" * 45)

constant_columns = [
    column
    for column in analysis_columns
    if numeric_df[column].nunique() <= 1
]

if constant_columns:
    print(constant_columns)
else:
    print("No constant variables found.")

print("\nNEAR-CONSTANT VARIABLES")
print("-" * 45)

near_constant_columns = []

for column in analysis_columns:
    proportions = numeric_df[column].value_counts(
        normalize=True,
        dropna=True,
    )

    if not proportions.empty and proportions.iloc[0] >= 0.95:
        near_constant_columns.append(column)

print(near_constant_columns)


# 7. DOMAIN VALIDATION

print("\nDOMAIN VALIDATION")
print("-" * 45)

range_checks = {
    "temperature_2m": (-50, 60),
    "relative_humidity_2m": (0, 100),
    "wind_speed_10m": (0, 200),
    "wind_direction_10m": (0, 360),
    "surface_pressure": (800, 1100),
    "cloud_cover": (0, 100),
}

domain_results = []

for column, (lower, upper) in range_checks.items():

    if column not in df.columns:
        continue

    invalid_count = (
        (df[column] < lower)
        | (df[column] > upper)
    ).sum()

    domain_results.append({
        "variable": column,
        "lower_limit": lower,
        "upper_limit": upper,
        "invalid_count": int(invalid_count),
    })

    print(column, ":", invalid_count, "out-of-range values")


# 8. NON-NEGATIVE VARIABLE VALIDATION

print("\nNON-NEGATIVE VALUE VALIDATION")
print("-" * 45)

non_negative_columns = [
    "precipitation",
    "us_aqi",
    "european_aqi",
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
]

negative_results = []

for column in non_negative_columns:

    if column not in df.columns:
        continue

    negative_count = (df[column] < 0).sum()

    negative_results.append({
        "variable": column,
        "negative_count": int(negative_count),
    })

    print(column, ":", negative_count, "negative values")


# 9. STATISTICAL SUMMARY

print("\nSTATISTICAL SUMMARY")
print("-" * 45)

summary = numeric_df.describe().T

print(summary.round(3).to_string())


# 10. POTENTIAL OUTLIERS USING IQR

print("\nPOTENTIAL OUTLIERS")
print("-" * 45)

outlier_results = []

for column in analysis_columns:

    values = numeric_df[column].dropna()

    if values.nunique() <= 1:
        continue

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)

    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outlier_count = (
        (values < lower_bound)
        | (values > upper_bound)
    ).sum()

    outlier_results.append({
        "variable": column,
        "outlier_count": int(outlier_count),
        "outlier_percentage": (
            outlier_count / len(values)
        ) * 100,
    })

    print(
        column,
        ":",
        outlier_count,
        "potential outliers",
    )


# 11. SAVE QUALITY REPORT

report_rows = []

for column in df.columns:

    report_rows.append({
        "column": column,
        "data_type": str(df[column].dtype),
        "missing_count": int(df[column].isnull().sum()),
        "unique_values": int(df[column].nunique()),
        "is_numeric_feature": column in analysis_columns,
        "is_constant": (
            column in constant_columns
        ),
        "is_near_constant": (
            column in near_constant_columns
        ),
    })

quality_report = pd.DataFrame(report_rows)

quality_report.to_csv(
    quality_report_file,
    index=False,
)


# 12. FINAL RESULTS

print("\nQUALITY ANALYSIS SUMMARY")
print("-" * 45)

print("Total records:", len(df))
print("Missing values:", int(df.isnull().sum().sum()))
print("Duplicate timestamps:", duplicate_timestamps)
print("Non-hourly intervals:", non_hourly_intervals)
print("Constant variables:", constant_columns)
print("Near-constant variables:", near_constant_columns)

print("\nQuality report saved at:")
print(quality_report_file)

print("\nHISTORICAL QUALITY ANALYSIS COMPLETED!")
