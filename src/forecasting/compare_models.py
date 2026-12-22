
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT_DIR / "reports/forecasting"

ridge = pd.read_csv(REPORT_DIR / "ridge_test.csv")
naive = pd.read_csv(REPORT_DIR / "naive_baseline_test.csv")

comparison = ridge.merge(
    naive,
    on=["variable", "horizon"],
    suffixes=("_ridge", "_naive"),
    validate="one_to_one",
)

comparison["mae_improvement_percent"] = (
    (
        comparison["mae_naive"]
        - comparison["mae_ridge"]
    )
    / comparison["mae_naive"].replace(0, float("nan"))
) * 100

comparison["rmse_improvement_percent"] = (
    (
        comparison["rmse_naive"]
        - comparison["rmse_ridge"]
    )
    / comparison["rmse_naive"].replace(0, float("nan"))
) * 100

comparison["better_by_mae"] = (
    comparison["mae_ridge"] < comparison["mae_naive"]
)

comparison.to_csv(
    REPORT_DIR / "ridge_vs_naive_by_horizon.csv",
    index=False,
)

summary = (
    comparison.groupby("variable")
    .agg(
        ridge_mean_mae=("mae_ridge", "mean"),
        naive_mean_mae=("mae_naive", "mean"),
        horizons_won=("better_by_mae", "sum"),
        total_horizons=("horizon", "count"),
        mean_mae_improvement=("mae_improvement_percent", "mean"),
    )
    .reset_index()
)

summary.to_csv(
    REPORT_DIR / "ridge_vs_naive_summary.csv",
    index=False,
)

print("\nRIDGE VS NAIVE BASELINE")
print("=" * 70)
print(summary.to_string(index=False))

print("\nSaved comparison reports.")
