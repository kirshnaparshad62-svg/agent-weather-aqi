import pandas as pd
base = pd.read_csv("data/processed/live/live_naive_predictions.csv")
ridge = pd.read_csv("data/processed/live/live_predictions.csv")
for df, columns in [
    (base, ["forecast_origin_time", "target_time"]),
    (ridge, ["forecast_origin_time", "forecast_time"]),
]:
    for col in columns:
        df[col] = pd.to_datetime(df[col], utc=True)
ridge_full = ridge[ridge["feature_set"] == "full_retrospective"].copy()
base_origin = base["forecast_origin_time"].iloc[0]
ridge_origin = ridge_full["forecast_origin_time"].iloc[0]
base_times = sorted(base["target_time"].unique())
ridge_times = sorted(ridge_full["forecast_time"].unique())
print("BASELINE origin:", base_origin)
print("RIDGE origin:   ", ridge_origin)
print("Origins match:  ", base_origin == ridge_origin)
print("Baseline hours:", len(base_times))
print("Ridge hours:   ", len(ridge_times))
print("Target times match:", base_times == ridge_times)
print("Baseline rows:", len(base))
print("Full Ridge rows:", len(ridge_full))
if base_origin != ridge_origin or base_times != ridge_times:
    raise ValueError("Forecast runs are not aligned.")
print("\nSUCCESS: Both forecast runs are aligned.")
