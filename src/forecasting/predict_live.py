import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
# ==================================================
# CONFIGURATION
# ==================================================
LIVE_FEATURES_PATH = Path(
    "data/processed/live/live_features.csv"
)
METADATA_PATH = Path(
    "reports/forecasting/model_metadata.json"
)
MODEL_DIR = Path("models/forecasting")
OUTPUT_DIR = Path("data/processed/live")
OUTPUT_PATH = OUTPUT_DIR / "live_predictions.csv"
FEATURE_SETS = [
    "calendar_only",
    "full_retrospective",
]
# ==================================================
# 1. LOAD METADATA AND LIVE FEATURES
# ==================================================
print("\nLoading model metadata and live features...")
with METADATA_PATH.open("r", encoding="utf-8") as file:
    metadata = json.load(file)
live = pd.read_csv(LIVE_FEATURES_PATH)
if len(live) != 1:
    raise ValueError(
        f"Expected one live feature row, found {len(live)}"
    )
forecast_origin = pd.to_datetime(
    live["forecast_origin_time"].iloc[0],
    utc=True,
).tz_convert("Asia/Karachi")
targets = metadata["targets"]
horizons = metadata["horizons_hours"]
if len(targets) != 10:
    raise ValueError(
        f"Expected 10 targets, found {len(targets)}"
    )
if horizons != list(range(1, 25)):
    raise ValueError(
        "Expected forecast horizons from 1 through 24."
    )
print("Forecast origin:", forecast_origin)
print("Targets:", len(targets))
print("Horizons:", len(horizons))
# ==================================================
# 2. RUN MODEL INFERENCE
# ==================================================
prediction_tables = []
for feature_set in FEATURE_SETS:
    print(f"\nProcessing feature set: {feature_set}")
    feature_columns = metadata[
        "feature_sets"
    ][feature_set]["feature_columns"]
    expected_count = (
        235 if feature_set == "full_retrospective" else 11
    )
    if len(feature_columns) != expected_count:
        raise ValueError(
            f"{feature_set}: expected {expected_count} features, "
            f"found {len(feature_columns)}"
        )
    missing = [
        column
        for column in feature_columns
        if column not in live.columns
    ]
    if missing:
        raise ValueError(
            f"{feature_set} missing live features: {missing}"
        )
    X = live[feature_columns].apply(
        pd.to_numeric,
        errors="raise",
    )
    X_values = X.to_numpy(dtype=float)
    if not np.isfinite(X_values).all():
        raise ValueError(
            f"{feature_set} contains non-finite input values."
        )
    if X.shape != (1, expected_count):
        raise ValueError(
            f"Unexpected input shape for {feature_set}: {X.shape}"
        )
    predictions = {}
    for target in targets:
        model_path = (
            MODEL_DIR
            / feature_set
            / f"{target}.joblib"
        )
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model artifact missing: {model_path}"
            )
        model = joblib.load(model_path)
        prediction = np.asarray(
            model.predict(X),
            dtype=float,
        )
        if prediction.shape != (1, 24):
            raise ValueError(
                f"{feature_set}/{target}: expected prediction "
                f"shape (1, 24), got {prediction.shape}"
            )
        if not np.isfinite(prediction).all():
            raise ValueError(
                f"{feature_set}/{target} produced "
                "non-finite predictions."
            )
        predictions[target] = prediction[0]
        print(f"  {target}: 24 predictions passed")
    # Build one row per forecast horizon.
    table = pd.DataFrame(predictions)
    table.insert(
        0,
        "forecast_time",
        [
            forecast_origin + pd.Timedelta(hours=hour)
            for hour in horizons
        ],
    )
    table.insert(0, "horizon_hours", horizons)
    table.insert(0, "feature_set", feature_set)
    table.insert(
        1,
        "forecast_origin_time",
        forecast_origin,
    )
    prediction_tables.append(table)
    print(
        f"{feature_set}: "
        f"{table.shape[0]} horizons × {len(targets)} targets"
    )
# ==================================================
# 3. COMBINE AND VALIDATE PREDICTIONS
# ==================================================
result = pd.concat(
    prediction_tables,
    ignore_index=True,
)
expected_rows = len(FEATURE_SETS) * len(horizons)
if result.shape[0] != expected_rows:
    raise ValueError(
        f"Expected {expected_rows} prediction rows, "
        f"found {result.shape[0]}"
    )
if result[targets].isna().any().any():
    raise ValueError(
        "Prediction output contains missing values."
    )
if not np.isfinite(
    result[targets].to_numpy(dtype=float)
).all():
    raise ValueError(
        "Prediction output contains non-finite values."
    )
for feature_set in FEATURE_SETS:
    subset = result.loc[
        result["feature_set"] == feature_set
    ]
    if subset["horizon_hours"].tolist() != horizons:
        raise ValueError(
            f"Incorrect horizon order for {feature_set}"
        )
    expected_times = [
        forecast_origin + pd.Timedelta(hours=hour)
        for hour in horizons
    ]
    actual_times = pd.to_datetime(
        subset["forecast_time"],
        utc=True,
    )
    expected_times_utc = pd.to_datetime(
        expected_times,
        utc=True,
    )
    if not actual_times.reset_index(drop=True).equals(
        pd.Series(expected_times_utc)
    ):
        raise ValueError(
            f"Incorrect forecast timestamps for {feature_set}"
        )
# ==================================================
# 4. SAVE PREDICTIONS
# ==================================================
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
result.to_csv(
    OUTPUT_PATH,
    index=False,
)
saved = pd.read_csv(OUTPUT_PATH)
if saved.shape != result.shape:
    raise ValueError(
        f"Saved output shape mismatch: {saved.shape}"
    )
print("\n" + "=" * 60)
print("LIVE MODEL INFERENCE COMPLETED")
print("=" * 60)
print("Forecast origin:", forecast_origin)
print("Feature sets:", len(FEATURE_SETS))
print("Targets:", len(targets))
print("Horizons per feature set:", len(horizons))
print("Total prediction rows:", len(result))
print("Output shape:", result.shape)
print("Output file:", OUTPUT_PATH)
print("\nSUCCESS: All model predictions passed validation.")
print("These are experimental predictions, not validated operational forecasts.")
