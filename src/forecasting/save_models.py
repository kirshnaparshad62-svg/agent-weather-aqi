import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
ROOT_DIR = Path(__file__).resolve().parents[2]
SPLIT_DIR = ROOT_DIR / "data/processed/historical/splits"
ALPHA_FILE = (
    ROOT_DIR
    / "reports/forecasting/feature_set_comparison/feature_set_selected_alphas.csv"
)
MODEL_DIR = ROOT_DIR / "models/forecasting"
METADATA_FILE = ROOT_DIR / "reports/forecasting/model_metadata.json"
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
HORIZONS = list(range(1, 25))
SAFE_FEATURES = [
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
def create_model(alpha):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha)),
    ])
def main():
    print("Loading training and validation data...")
    train = pd.read_csv(SPLIT_DIR / "train.csv")
    validation = pd.read_csv(SPLIT_DIR / "validation.csv")
    combined = pd.concat(
        [train, validation],
        ignore_index=True,
    )
    combined["forecast_origin_time"] = pd.to_datetime(
        combined["forecast_origin_time"],
        utc=True,
        errors="raise",
    )
    all_predictors = [
        column
        for column in train.columns
        if column != "forecast_origin_time"
        and not column.startswith("target_")
    ]
    feature_sets = {
        "calendar_only": SAFE_FEATURES,
        "full_retrospective": all_predictors,
    }
    alpha_df = pd.read_csv(ALPHA_FILE)
    required_alpha_columns = {
        "feature_set",
        "variable",
        "selected_alpha",
    }
    if not required_alpha_columns.issubset(alpha_df.columns):
        raise ValueError("Selected-alpha report has an invalid schema.")
    if alpha_df.duplicated(["feature_set", "variable"]).any():
        raise ValueError("Duplicate feature-set/variable alpha records.")
    expected_records = len(feature_sets) * len(TARGET_VARIABLES)
    if len(alpha_df) != expected_records:
        raise ValueError(
            f"Expected {expected_records} alpha records, "
            f"found {len(alpha_df)}."
        )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    metadata = {
        "artifact_type": "multi_horizon_ridge_forecasting",
        "schema_version": 1,
        "training_data": {
            "train_rows": len(train),
            "validation_rows": len(validation),
            "combined_rows": len(combined),
            "start": combined["forecast_origin_time"].min().isoformat(),
            "end": combined["forecast_origin_time"].max().isoformat(),
            "fit_data": "train_plus_validation",
        },
        "horizons_hours": HORIZONS,
        "targets": TARGET_VARIABLES,
        "feature_sets": {},
        "operational_status": {
            "calendar_only": (
                "conservative_benchmark; not independently "
                "validated for operational forecasting"
            ),
            "full_retrospective": (
                "retrospective_benchmark; historical feature "
                "availability at forecast origins is not validated"
            ),
        },
    }
    for set_name, feature_columns in feature_sets.items():
        print(f"\nSaving feature set: {set_name}")
        missing = [
            column
            for column in feature_columns
            if column not in combined.columns
        ]
        if missing:
            raise ValueError(
                f"Missing features for {set_name}: {missing}"
            )
        X = combined[feature_columns].to_numpy(dtype=float)
        if not np.isfinite(X).all():
            raise ValueError(
                f"Non-finite features found in {set_name}."
            )
        set_dir = MODEL_DIR / set_name
        set_dir.mkdir(parents=True, exist_ok=True)
        metadata["feature_sets"][set_name] = {
            "predictor_count": len(feature_columns),
            "feature_columns": feature_columns,
            "models": {},
        }
        for variable in TARGET_VARIABLES:
            target_columns = [
                f"target_{variable}_h{h:02d}"
                for h in HORIZONS
            ]
            missing_targets = [
                column
                for column in target_columns
                if column not in combined.columns
            ]
            if missing_targets:
                raise ValueError(
                    f"Missing targets for {variable}: {missing_targets}"
                )
            y = combined[target_columns].to_numpy(dtype=float)
            if not np.isfinite(y).all():
                raise ValueError(
                    f"Non-finite targets found for {variable}."
                )
            selected = alpha_df[
                (alpha_df["feature_set"] == set_name)
                & (alpha_df["variable"] == variable)
            ]
            if len(selected) != 1:
                raise ValueError(
                    f"Expected one selected alpha for "
                    f"{set_name}/{variable}."
                )
            alpha = float(selected.iloc[0]["selected_alpha"])
            model = create_model(alpha)
            model.fit(X, y)
            artifact_path = set_dir / f"{variable}.joblib"
            joblib.dump(model, artifact_path)
            metadata["feature_sets"][set_name]["models"][variable] = {
                "file": str(artifact_path.relative_to(ROOT_DIR)),
                "alpha": alpha,
                "output_horizons": 24,
                "target_columns": target_columns,
            }
            print(
                f"  {variable}: alpha={alpha:g}, "
                f"saved={artifact_path.name}"
            )
    with METADATA_FILE.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
    print("\nModel saving completed.")
    print("Model directory:", MODEL_DIR)
    print("Metadata:", METADATA_FILE)
if __name__ == "__main__":
    main()
