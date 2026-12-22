from pathlib import Path
import pandas as pd
base = Path("reports/forecasting")
feature = pd.read_csv(base / "feature_set_comparison/feature_set_validation.csv")
naive = pd.read_csv(base / "naive_baseline_validation.csv")
ridge = pd.read_csv(base / "ridge_validation.csv")
# Prepare the three candidates at each forecast horizon.
candidates = {
    "naive": naive[["variable", "horizon", "mae"]].copy(),
    "calendar_only": feature.loc[
        feature["feature_set"] == "calendar_only",
        ["variable", "horizon", "mae"],
    ].copy(),
    "full_retrospective": ridge[["variable", "horizon", "mae"]].copy(),
}
for name, df in candidates.items():
    df.rename(columns={"mae": name}, inplace=True)
comparison = None
for df in candidates.values():
    comparison = df if comparison is None else comparison.merge(
        df, on=["variable", "horizon"], validate="one_to_one"
    )
metrics = []
for variable, group in comparison.groupby("variable"):
    row = {"variable": variable}
    for name in candidates:
        row[f"{name}_mean_mae"] = group[name].mean()
        row[f"{name}_horizons_won"] = int(
            (group[name] == group[list(candidates)].min(axis=1)).sum()
        )
    scores = {name: group[name].mean() for name in candidates}
    row["selected_candidate"] = min(scores, key=scores.get)
    row["selected_mean_mae"] = scores[row["selected_candidate"]]
    metrics.append(row)
result = pd.DataFrame(metrics).sort_values("variable")
output = base / "validation_model_selection.csv"
result.to_csv(output, index=False)
print("\nVALIDATION MODEL SELECTION")
print(result.round(4).to_string(index=False))
print(f"\nSaved: {output}")
print("\nSelection uses validation MAE only.")
