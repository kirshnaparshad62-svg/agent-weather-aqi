from pathlib import Path
import pandas as pd
base = Path("reports/forecasting")
files = [
    "feature_set_comparison/feature_set_validation.csv",
    "naive_baseline_validation.csv",
    "ridge_validation.csv",
]
for filename in files:
    df = pd.read_csv(base / filename)
    print(f"\n--- {filename} ---")
    print("Columns:", list(df.columns))
    print(df.head(3).to_string(index=False))
    print("Rows:", len(df))
