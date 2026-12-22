
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT_DIR / "data/processed/historical/splits"
REPORT_DIR = ROOT_DIR / "reports/forecasting/feature_set_comparison"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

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

HORIZONS = range(1, 25)

ALPHA_VALUES = [
    0.1, 1.0, 10.0, 100.0,
    300.0, 1000.0, 3000.0, 10000.0,
]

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


# --------------------------------------------------
# LOAD AND VALIDATE SPLITS
# --------------------------------------------------

print("\nLoading chronological datasets...")

splits = {
    name: pd.read_csv(SPLIT_DIR / f"{name}.csv")
    for name in ["train", "validation", "test"]
}

for name, df in splits.items():
    print(f"{name}: {df.shape}")

    df["forecast_origin_time"] = pd.to_datetime(
        df["forecast_origin_time"],
        utc=True,
        errors="raise",
    )

    if df["forecast_origin_time"].isna().any():
        raise ValueError(f"Missing forecast origins in {name}.")

    if df["forecast_origin_time"].duplicated().any():
        raise ValueError(f"Duplicate forecast origins in {name}.")


# --------------------------------------------------
# DEFINE FEATURE SETS
# --------------------------------------------------

all_predictors = [
    column
    for column in splits["train"].columns
    if column != "forecast_origin_time"
    and not column.startswith("target_")
]

feature_sets = {
    "calendar_only": SAFE_FEATURES,
    "full_retrospective": all_predictors,
}

for set_name, columns in feature_sets.items():

    if len(columns) != len(set(columns)):
        raise ValueError(f"Duplicate predictors in {set_name}.")

    for split_name, df in splits.items():

        missing = [c for c in columns if c not in df.columns]

        if missing:
            raise ValueError(
                f"Missing predictors in {split_name}/{set_name}: {missing}"
            )

        X = df[columns].to_numpy(dtype=float)

        if not np.isfinite(X).all():
            raise ValueError(
                f"Non-finite predictors in {split_name}/{set_name}."
            )

    print(f"{set_name}: {len(columns)} predictors")


# --------------------------------------------------
# VALIDATE TARGETS AND TARGET TIMESTAMPS
# --------------------------------------------------

target_columns = {
    variable: [
        f"target_{variable}_h{h:02d}"
        for h in HORIZONS
    ]
    for variable in TARGET_VARIABLES
}

for split_name, df in splits.items():

    for variable, columns in target_columns.items():

        missing = [c for c in columns if c not in df.columns]

        if missing:
            raise ValueError(
                f"Missing targets in {split_name}: {missing}"
            )

        values = df[columns].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite target values: {split_name}/{variable}"
            )

    for horizon in HORIZONS:

        time_column = f"target_time_h{horizon:02d}"

        if time_column not in df.columns:
            raise ValueError(
                f"Missing target timestamp: {time_column}"
            )

        actual_times = pd.to_datetime(
            df[time_column],
            utc=True,
            errors="raise",
        )

        expected_times = (
            df["forecast_origin_time"]
            + pd.Timedelta(hours=horizon)
        )

        if not actual_times.equals(expected_times):
            raise ValueError(
                f"Target timestamp alignment failed: "
                f"{split_name}, horizon {horizon}"
            )

print("\nTarget and timestamp validation passed.")


# --------------------------------------------------
# MODEL HELPERS
# --------------------------------------------------

def create_model(alpha):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha)),
    ])


def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    if np.var(actual) == 0:
        r2 = np.nan
    else:
        r2 = r2_score(actual, predicted)

    return mae, rmse, r2


# --------------------------------------------------
# RUN BOTH EXPERIMENTS
# --------------------------------------------------

validation_results = []
test_results = []
alpha_results = []

for set_name, feature_columns in feature_sets.items():

    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {set_name.upper()}")
    print("=" * 65)

    train = splits["train"]
    validation = splits["validation"]
    test = splits["test"]

    X_train = train[feature_columns]
    X_validation = validation[feature_columns]
    X_test = test[feature_columns]

    combined = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    X_combined = combined[feature_columns]

    for variable, columns in target_columns.items():

        print(f"\nProcessing {variable}...")

        y_train = train[columns]
        y_validation = validation[columns]
        y_test = test[columns]
        y_combined = combined[columns]

        best_alpha = None
        best_validation_mae = float("inf")

        # Tune alpha using validation data only.
        for alpha in ALPHA_VALUES:

            model = create_model(alpha)

            model.fit(X_train, y_train)

            predictions = model.predict(X_validation)

            score = mean_absolute_error(
                y_validation.to_numpy().ravel(),
                predictions.ravel(),
            )

            if score < best_validation_mae:
                best_validation_mae = score
                best_alpha = alpha

        alpha_results.append({
            "feature_set": set_name,
            "variable": variable,
            "selected_alpha": best_alpha,
            "validation_mae": best_validation_mae,
            "predictor_count": len(feature_columns),
        })

        print("Selected alpha:", best_alpha)
        print("Validation MAE:", round(best_validation_mae, 4))

        # Refit on training + validation.
        final_model = create_model(best_alpha)

        final_model.fit(X_combined, y_combined)

        test_predictions = final_model.predict(X_test)

        # Untouched test evaluation.
        for index, horizon in enumerate(HORIZONS):

            actual = y_test.iloc[:, index].to_numpy()
            predicted = test_predictions[:, index]

            mae, rmse, r2 = calculate_metrics(
                actual,
                predicted,
            )

            test_results.append({
                "feature_set": set_name,
                "variable": variable,
                "horizon": horizon,
                "alpha": best_alpha,
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
                "samples": len(actual),
                "target_is_constant": np.var(actual) == 0,
            })

        # Validation metrics using the selected alpha.
        validation_model = create_model(best_alpha)

        validation_model.fit(X_train, y_train)

        validation_predictions = validation_model.predict(
            X_validation
        )

        for index, horizon in enumerate(HORIZONS):

            actual = y_validation.iloc[:, index].to_numpy()
            predicted = validation_predictions[:, index]

            mae, rmse, r2 = calculate_metrics(
                actual,
                predicted,
            )

            validation_results.append({
                "feature_set": set_name,
                "variable": variable,
                "horizon": horizon,
                "alpha": best_alpha,
                "mae": mae,
                "rmse": rmse,
                "r2": r2,
                "samples": len(actual),
                "target_is_constant": np.var(actual) == 0,
            })


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

validation_df = pd.DataFrame(validation_results)
test_df = pd.DataFrame(test_results)
alpha_df = pd.DataFrame(alpha_results)

validation_df.to_csv(
    REPORT_DIR / "feature_set_validation.csv",
    index=False,
)

test_df.to_csv(
    REPORT_DIR / "feature_set_test.csv",
    index=False,
)

alpha_df.to_csv(
    REPORT_DIR / "feature_set_selected_alphas.csv",
    index=False,
)


# --------------------------------------------------
# SUMMARIES
# --------------------------------------------------

summary = (
    test_df.groupby(["feature_set", "variable"])
    .agg(
        mean_mae=("mae", "mean"),
        mean_rmse=("rmse", "mean"),
        mean_r2=("r2", "mean"),
        horizons=("horizon", "count"),
        constant_horizons=("target_is_constant", "sum"),
    )
    .reset_index()
)

summary.to_csv(
    REPORT_DIR / "feature_set_test_summary.csv",
    index=False,
)

print("\n" + "=" * 65)
print("FEATURE SET EXPERIMENTS COMPLETED")
print("=" * 65)

print(summary.to_string(index=False))

print("\nReports saved in:", REPORT_DIR)
