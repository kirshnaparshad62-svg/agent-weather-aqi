
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT_DIR / "data/processed/historical/splits"
REPORT_DIR = ROOT_DIR / "reports/forecasting"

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
    0.1,
    1.0,
    10.0,
    100.0,
    300.0,
    1000.0,
    3000.0,
    10000.0,
]


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nLoading chronological datasets...")

train = pd.read_csv(SPLIT_DIR / "train.csv")
validation = pd.read_csv(SPLIT_DIR / "validation.csv")
test = pd.read_csv(SPLIT_DIR / "test.csv")

print("Train:", train.shape)
print("Validation:", validation.shape)
print("Test:", test.shape)


# --------------------------------------------------
# IDENTIFY PREDICTORS AND TARGETS
# --------------------------------------------------

def get_predictor_columns(data):
    return [
        column
        for column in data.columns
        if column != "forecast_origin_time"
        and not column.startswith("target_")
    ]


feature_columns = get_predictor_columns(train)

print("\nNumber of predictors:", len(feature_columns))

for name, data in [
    ("train", train),
    ("validation", validation),
    ("test", test),
]:
    if feature_columns != get_predictor_columns(data):
        raise ValueError(f"Predictor columns differ in {name} dataset.")

    if data[feature_columns].isna().any().any():
        raise ValueError(f"Missing predictor values in {name} dataset.")

    if not np.isfinite(data[feature_columns].to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite predictor values in {name} dataset.")


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_target_columns(variable):
    return [
        f"target_{variable}_h{horizon:02d}"
        for horizon in HORIZONS
    ]


def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # R² is undefined when actual values are constant.
    if np.var(y_true) == 0:
        r2 = np.nan
    else:
        r2 = r2_score(y_true, y_pred)

    return mae, rmse, r2


def create_model(alpha):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("ridge", Ridge(alpha=alpha)),
    ])


# --------------------------------------------------
# TRAIN AND TUNE RIDGE MODELS
# --------------------------------------------------

print("\nStarting Ridge Regression...")

X_train = train[feature_columns]
X_validation = validation[feature_columns]
X_test = test[feature_columns]

validation_results = []
test_results = []
selected_alphas = []

for variable in TARGET_VARIABLES:

    print(f"\nProcessing: {variable}")

    target_columns = get_target_columns(variable)

    for column in target_columns:
        if column not in train.columns:
            raise ValueError(f"Missing target column: {column}")

    y_train = train[target_columns]
    y_validation = validation[target_columns]
    y_test = test[target_columns]

    best_alpha = None
    best_validation_mae = float("inf")

    # Tune alpha using validation data only.
    for alpha in ALPHA_VALUES:

        model = create_model(alpha)

        model.fit(X_train, y_train)

        predictions = model.predict(X_validation)

        validation_mae = mean_absolute_error(
            y_validation.to_numpy().ravel(),
            predictions.ravel(),
        )

        if validation_mae < best_validation_mae:
            best_validation_mae = validation_mae
            best_alpha = alpha

    print("Selected alpha:", best_alpha)
    print("Validation MAE:", round(best_validation_mae, 4))

    selected_alphas.append({
        "variable": variable,
        "selected_alpha": best_alpha,
        "validation_mae": best_validation_mae,
    })

    # Refit using training + validation data.
    combined_data = pd.concat(
        [train, validation],
        ignore_index=True,
    )

    X_combined = combined_data[feature_columns]
    y_combined = combined_data[target_columns]

    final_model = create_model(best_alpha)
    final_model.fit(X_combined, y_combined)

    # Evaluate on the untouched test dataset.
    test_predictions = final_model.predict(X_test)

    for index, horizon in enumerate(HORIZONS):

        actual = y_test.iloc[:, index].to_numpy()
        predicted = test_predictions[:, index]

        mae, rmse, r2 = calculate_metrics(actual, predicted)

        test_results.append({
            "variable": variable,
            "horizon": horizon,
            "alpha": best_alpha,
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "samples": len(actual),
            "target_is_constant": np.var(actual) == 0,
        })

    # Save validation results using the selected alpha.
    validation_model = create_model(best_alpha)
    validation_model.fit(X_train, y_train)

    validation_predictions = validation_model.predict(X_validation)

    for index, horizon in enumerate(HORIZONS):

        actual = y_validation.iloc[:, index].to_numpy()
        predicted = validation_predictions[:, index]

        mae, rmse, r2 = calculate_metrics(actual, predicted)

        validation_results.append({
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
alpha_df = pd.DataFrame(selected_alphas)

validation_df.to_csv(
    REPORT_DIR / "ridge_validation.csv",
    index=False,
)

test_df.to_csv(
    REPORT_DIR / "ridge_test.csv",
    index=False,
)

alpha_df.to_csv(
    REPORT_DIR / "ridge_selected_alphas.csv",
    index=False,
)


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

summary = (
    test_df.groupby("variable")[["mae", "rmse", "r2"]]
    .mean()
    .reset_index()
)

summary.to_csv(
    REPORT_DIR / "ridge_test_summary.csv",
    index=False,
)

print("\n" + "=" * 60)
print("RIDGE REGRESSION COMPLETED")
print("=" * 60)

print("\nSelected alpha values:")
print(alpha_df.to_string(index=False))

print("\nTest summary (mean across 24 horizons):")
print(summary.to_string(index=False))

print("\nSaved reports in:", REPORT_DIR)
