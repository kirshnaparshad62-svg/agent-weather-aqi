
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

INPUT_FILE = Path(
    "data/processed/historical/historical_forecasting_features.csv"
)

OUTPUT_DIR = Path("data/processed/historical/splits")

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15

FORECAST_HORIZON = 24

TARGET_VARIABLES = [
    "us_aqi",
    "pm2_5",
    "temperature_2m",
    "precipitation",
    "precipitation_probability",
    "relative_humidity_2m",
    "uv_index",
    "wind_speed_10m",
    "wind_direction_sin",
    "wind_direction_cos",
]


# --------------------------------------------------
# LOAD AND VALIDATE DATA
# --------------------------------------------------

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = ["forecast_origin_time"]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    df["forecast_origin_time"] = pd.to_datetime(
        df["forecast_origin_time"],
        utc=True
    )

    df = df.sort_values(
        "forecast_origin_time"
    ).reset_index(drop=True)

    if df["forecast_origin_time"].duplicated().any():
        raise ValueError("Duplicate forecast origins found.")

    intervals = df["forecast_origin_time"].diff().dropna()

    if not intervals.eq(pd.Timedelta(hours=1)).all():
        raise ValueError(
            "Forecast origins are not continuously hourly."
        )

    return df


# --------------------------------------------------
# IDENTIFY FEATURES AND TARGETS
# --------------------------------------------------

def identify_columns(df):

    target_columns = [
        column
        for column in df.columns
        if column.startswith("target_")
    ]

    predictor_columns = [
        column
        for column in df.columns
        if column not in target_columns
        and column != "forecast_origin_time"
    ]

    if not target_columns:
        raise ValueError("No target columns found.")

    if not predictor_columns:
        raise ValueError("No predictor columns found.")

    return predictor_columns, target_columns


# --------------------------------------------------
# CHRONOLOGICAL SPLIT
# --------------------------------------------------

def create_splits(df, predictor_columns, target_columns):

    total_rows = len(df)

    train_boundary = int(
        total_rows * TRAIN_RATIO
    )

    validation_boundary = int(
        total_rows * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    train_candidates = df.iloc[:train_boundary].copy()

    validation_candidates = df.iloc[
        train_boundary:validation_boundary
    ].copy()

    test_candidates = df.iloc[
        validation_boundary:
    ].copy()

    # Remove the final 24 origins from training
    train_df = train_candidates.iloc[
        :-FORECAST_HORIZON
    ].copy()

    # Remove the final 24 origins from validation
    validation_df = validation_candidates.iloc[
        :-FORECAST_HORIZON
    ].copy()

    test_df = test_candidates.copy()

    return train_df, validation_df, test_df


# --------------------------------------------------
# TARGET TIMESTAMP VALIDATION
# --------------------------------------------------

def validate_target_boundaries(
    train_df,
    validation_df,
    test_df
):

    partitions = {
        "TRAIN": train_df,
        "VALIDATION": validation_df,
        "TEST": test_df,
    }

    for name, partition in partitions.items():

        if partition.empty:
            raise ValueError(
                f"{name} partition is empty."
            )

    train_end = train_df["forecast_origin_time"].max()

    validation_start = validation_df[
        "forecast_origin_time"
    ].min()

    validation_end = validation_df[
        "forecast_origin_time"
    ].max()

    test_start = test_df[
        "forecast_origin_time"
    ].min()

    # The final training target must precede validation.
    train_target_end = (
        train_end + pd.Timedelta(hours=FORECAST_HORIZON)
    )

    if train_target_end >= validation_start:
        raise ValueError(
            "Training target window overlaps validation."
        )

    # The final validation target must precede testing.
    validation_target_end = (
        validation_end + pd.Timedelta(hours=FORECAST_HORIZON)
    )

    if validation_target_end >= test_start:
        raise ValueError(
            "Validation target window overlaps testing."
        )

    print("\nTARGET BOUNDARY VALIDATION")
    print("-" * 50)

    print(
        "Training final target:",
        train_target_end
    )

    print(
        "Validation first origin:",
        validation_start
    )

    print(
        "Validation final target:",
        validation_target_end
    )

    print(
        "Testing first origin:",
        test_start
    )

    print("PASSED: No cross-partition target overlap.")


# --------------------------------------------------
# SAVE PARTITIONS
# --------------------------------------------------

def save_splits(
    train_df,
    validation_df,
    test_df
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_df.to_csv(
        OUTPUT_DIR / "train.csv",
        index=False
    )

    validation_df.to_csv(
        OUTPUT_DIR / "validation.csv",
        index=False
    )

    test_df.to_csv(
        OUTPUT_DIR / "test.csv",
        index=False
    )

    print("\nFILES SAVED")
    print("-" * 50)

    print(OUTPUT_DIR / "train.csv")
    print(OUTPUT_DIR / "validation.csv")
    print(OUTPUT_DIR / "test.csv")


# --------------------------------------------------
# SPLIT REPORT
# --------------------------------------------------

def generate_report(
    train_df,
    validation_df,
    test_df,
    predictor_columns,
    target_columns
):

    report = []

    partitions = {
        "train": train_df,
        "validation": validation_df,
        "test": test_df,
    }

    for name, partition in partitions.items():

        report.append({
            "partition": name,
            "rows": len(partition),
            "start_time": partition[
                "forecast_origin_time"
            ].min(),
            "end_time": partition[
                "forecast_origin_time"
            ].max(),
            "predictor_count": len(predictor_columns),
           "target_value_count": len([
    c for c in target_columns
    if not c.startswith("target_time_")
]),
"target_timestamp_count": len([
    c for c in target_columns
    if c.startswith("target_time_")
]),
        })

    report_df = pd.DataFrame(report)

    report_df.to_csv(
        OUTPUT_DIR / "split_summary.csv",
        index=False
    )

    print("\nSPLIT SUMMARY")
    print("-" * 50)

    print(
        report_df.to_string(index=False)
    )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("\nCHRONOLOGICAL DATA SPLITTING")
    print("=" * 60)

    df = load_data()

    predictor_columns, target_columns = (
        identify_columns(df)
    )

    print("Original dataset:", df.shape)
    print("Potential predictors:", len(predictor_columns))
    print("Target columns:", len(target_columns))

    train_df, validation_df, test_df = create_splits(
        df,
        predictor_columns,
        target_columns
    )

    validate_target_boundaries(
        train_df,
        validation_df,
        test_df
    )

    save_splits(
        train_df,
        validation_df,
        test_df
    )

    generate_report(
        train_df,
        validation_df,
        test_df,
        predictor_columns,
        target_columns
    )

    print("\nFINAL VALIDATION")
    print("=" * 60)

    print("Original rows:", len(df))

    print(
        "Retained rows:",
        len(train_df) + len(validation_df) + len(test_df)
    )

    print(
        "Removed rows:",
        len(df) - (
            len(train_df)
            + len(validation_df)
            + len(test_df)
        )
    )

    print("\nSUCCESS: Chronological splitting completed.")


if __name__ == "__main__":
    main()
