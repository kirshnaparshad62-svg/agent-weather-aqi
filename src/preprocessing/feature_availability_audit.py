
import re
from pathlib import Path

import pandas as pd


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "historical"
    / "historical_forecasting_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "reports"
    / "data_quality"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

AUDIT_FILE = OUTPUT_DIR / "feature_availability_audit.csv"
SUMMARY_FILE = OUTPUT_DIR / "feature_availability_summary.txt"


# ==================================================
# 2. DEFINE ORIGINAL PREDICTOR VARIABLES
# ==================================================

WEATHER_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "surface_pressure",
    "cloud_cover",
]

AIR_QUALITY_VARIABLES = [
    "us_aqi",
    "european_aqi",
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
]

DERIVED_VARIABLES = [
    "wind_direction_sin",
    "wind_direction_cos",
]

PREDICTOR_VARIABLES = (
    WEATHER_VARIABLES
    + AIR_QUALITY_VARIABLES
    + DERIVED_VARIABLES
)

CALENDAR_FEATURES = [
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
]


# ==================================================
# 3. DEFINE SOURCE INFORMATION
# ==================================================

SOURCE_MAP = {}

for variable in WEATHER_VARIABLES:
    SOURCE_MAP[variable] = "ERA5 reanalysis"

for variable in AIR_QUALITY_VARIABLES:
    SOURCE_MAP[variable] = "CAMS Global air-quality model"

SOURCE_MAP["wind_direction_sin"] = (
    "ERA5 wind direction (derived)"
)

SOURCE_MAP["wind_direction_cos"] = (
    "ERA5 wind direction (derived)"
)


# ==================================================
# 4. LOAD DATASET COLUMNS
# ==================================================

def load_columns():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(
        INPUT_FILE,
        nrows=0,
    )

    columns = df.columns.tolist()

    if "forecast_origin_time" not in columns:
        raise ValueError(
            "Missing forecast_origin_time column."
        )

    predictor_columns = [
        column
        for column in columns
        if column != "forecast_origin_time"
        and not column.startswith("target_")
    ]

    if not predictor_columns:
        raise ValueError(
            "No predictor columns found."
        )

    return predictor_columns


# ==================================================
# 5. IDENTIFY FEATURE TYPE
# ==================================================

def classify_feature(feature_name):

    # Calendar features are known in advance.

    if feature_name in CALENDAR_FEATURES:

        return {
            "source": "Forecast origin timestamp",
            "feature_type": "Calendar feature",
            "availability": "SAFE",
            "reason": (
                "Calendar information is known "
                "before making a forecast."
            ),
            "recommendation": (
                "Suitable for both historical "
                "and operational forecasting."
            ),
        }

    # Identify original measurement variable.

    matched_variable = None

    for variable in sorted(
        PREDICTOR_VARIABLES,
        key=len,
        reverse=True,
    ):

        if (
            feature_name == variable
            or feature_name.startswith(variable + "_")
        ):
            matched_variable = variable
            break

    if matched_variable is None:

        return {
            "source": "Unknown",
            "feature_type": "Unclassified",
            "availability": "REVIEW",
            "reason": (
                "The feature does not match "
                "a recognized predictor definition."
            ),
            "recommendation": (
                "Investigate before model training."
            ),
        }

    source = SOURCE_MAP[matched_variable]

    # Current measurement.

    if feature_name == matched_variable:

        return {
            "source": source,
            "feature_type": "Current measurement",
            "availability": "CONDITIONAL",
            "reason": (
                "The historical source may publish "
                "this measurement after the forecast origin."
            ),
            "recommendation": (
                "Check actual publication and retrieval "
                "time before operational use."
            ),
        }

    # Lag features.

    lag_match = re.fullmatch(
        re.escape(matched_variable) + r"_lag_(\d+)h",
        feature_name,
    )

    if lag_match:

        lag_hours = int(lag_match.group(1))

        return {
            "source": source,
            "feature_type": "Lagged measurement",
            "availability": "CONDITIONAL",
            "reason": (
                f"Uses a measurement from {lag_hours} "
                "hours before the forecast origin. "
                "Its availability depends on source delay."
            ),
            "recommendation": (
                "Use only when the historical measurement "
                "was available by the forecast origin."
            ),
        }

    # Rolling statistics.

    rolling_match = re.fullmatch(
        re.escape(matched_variable)
        + r"_rolling_(mean|std)_(\d+)h",
        feature_name,
    )

    if rolling_match:

        statistic = rolling_match.group(1)
        window = int(rolling_match.group(2))

        return {
            "source": source,
            "feature_type": "Rolling statistic",
            "availability": "CONDITIONAL",
            "reason": (
                f"Uses a {window}-hour rolling "
                f"{statistic} ending at the forecast origin. "
                "Its availability depends on the underlying data."
            ),
            "recommendation": (
                "Check availability of every observation "
                "used in the rolling window."
            ),
        }

    return {
        "source": source,
        "feature_type": "Unrecognized measurement feature",
        "availability": "REVIEW",
        "reason": (
            "Recognized source variable, "
            "but feature naming is not recognized."
        ),
        "recommendation": (
            "Investigate before model training."
        ),
    }


# ==================================================
# 6. BUILD AVAILABILITY AUDIT
# ==================================================

def build_audit(predictor_columns):

    records = []

    for feature in predictor_columns:

        classification = classify_feature(feature)

        records.append({
            "feature_name": feature,
            **classification,
        })

    audit_df = pd.DataFrame(records)

    return audit_df


# ==================================================
# 7. VALIDATE AUDIT RESULTS
# ==================================================

def validate_audit(audit_df):

    if audit_df["feature_name"].duplicated().any():
        raise ValueError(
            "Duplicate features found in audit."
        )

    if audit_df["availability"].isna().any():
        raise ValueError(
            "Missing availability classifications."
        )

    unclassified = audit_df[
        audit_df["availability"] == "REVIEW"
    ]

    if not unclassified.empty:

        print("\nWARNING: Features require manual review.")

        print(
            unclassified["feature_name"].tolist()
        )

    if len(audit_df) != 235:

        print(
            f"\nWARNING: Expected 235 predictors, "
            f"found {len(audit_df)}."
        )

    else:

        print(
            "\nPredictor count validation: PASSED"
        )


# ==================================================
# 8. SAVE AUDIT RESULTS
# ==================================================

def save_results(audit_df):

    audit_df.to_csv(
        AUDIT_FILE,
        index=False,
    )

    summary = audit_df[
        "availability"
    ].value_counts()

    lines = [
        "FEATURE AVAILABILITY AUDIT",
        "=" * 55,
        f"Total predictors: {len(audit_df)}",
        "",
        "AVAILABILITY SUMMARY",
        "-" * 55,
    ]

    for status, count in summary.items():

        lines.append(
            f"{status}: {count}"
        )

    lines.extend([
        "",
        "FEATURE TYPE SUMMARY",
        "-" * 55,
    ])

    type_summary = audit_df[
        "feature_type"
    ].value_counts()

    for feature_type, count in type_summary.items():

        lines.append(
            f"{feature_type}: {count}"
        )

    lines.extend([
        "",
        "IMPORTANT LIMITATION",
        "-" * 55,
        (
            "This audit classifies features based on "
            "their definitions and known source types."
        ),
        (
            "It does not prove when historical observations "
            "were actually published or available."
        ),
        (
            "Publication-time verification is required "
            "before operational forecasting."
        ),
    ])

    SUMMARY_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("\nFILES SAVED")
    print("-" * 55)

    print(AUDIT_FILE)
    print(SUMMARY_FILE)


# ==================================================
# 9. MAIN
# ==================================================

def main():

    print("\nFEATURE AVAILABILITY AUDIT")
    print("=" * 55)

    predictor_columns = load_columns()

    print(
        "Predictors identified:",
        len(predictor_columns),
    )

    audit_df = build_audit(
        predictor_columns
    )

    validate_audit(audit_df)

    print("\nAVAILABILITY SUMMARY")
    print("-" * 55)

    print(
        audit_df["availability"].value_counts().to_string()
    )

    print("\nFEATURE TYPE SUMMARY")
    print("-" * 55)

    print(
        audit_df["feature_type"].value_counts().to_string()
    )

    save_results(audit_df)

    print("\nFEATURE AVAILABILITY AUDIT COMPLETED!")


if __name__ == "__main__":
    main()
