
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# 1. PROJECT PATHS

project_root = Path(__file__).resolve().parents[2]

input_file = (
    project_root
    / "data"
    / "processed"
    / "historical"
    / "weather_aqi_historical_merged.csv"
)

output_folder = project_root / "reports" / "historical"
output_folder.mkdir(parents=True, exist_ok=True)

pearson_image = output_folder / "historical_pearson_correlation.png"
spearman_image = output_folder / "historical_spearman_correlation.png"

pearson_csv = output_folder / "historical_pearson_correlation.csv"
spearman_csv = output_folder / "historical_spearman_correlation.csv"


# 2. LOAD HISTORICAL DATA

if not input_file.exists():
    raise FileNotFoundError(
        f"Historical dataset not found: {input_file}"
    )

df = pd.read_csv(input_file)

if df.empty:
    raise ValueError("Historical dataset is empty.")


# 3. SELECT ACTUAL WEATHER AND AQI VARIABLES

selected_columns = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "surface_pressure",
    "cloud_cover",
    "us_aqi",
    "european_aqi",
    "pm2_5",
    "pm10",
    "carbon_monoxide",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "ozone",
]

missing_columns = [
    column
    for column in selected_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

numeric_df = df[selected_columns].apply(
    pd.to_numeric,
    errors="raise"
)

print("\nHISTORICAL CORRELATION ANALYSIS")
print("-" * 50)

print("Dataset shape:", df.shape)
print("Observations:", len(df))
print("Selected variables:", len(selected_columns))


# 4. CHECK CONSTANT AND MISSING VALUES

constant_columns = [
    column
    for column in numeric_df.columns
    if numeric_df[column].nunique() <= 1
]

if constant_columns:
    print("\nConstant variables:", constant_columns)

    numeric_df = numeric_df.drop(
        columns=constant_columns
    )

if numeric_df.isnull().any().any():
    raise ValueError(
        "Missing values detected in selected variables."
    )


# 5. CALCULATE CORRELATIONS

pearson_corr = numeric_df.corr(
    method="pearson"
)

spearman_corr = numeric_df.corr(
    method="spearman"
)

print("\nPEARSON CORRELATION MATRIX")
print(pearson_corr.round(2))

print("\nSPEARMAN CORRELATION MATRIX")
print(spearman_corr.round(2))


# 6. CREATE HEATMAP FUNCTION

def save_correlation_heatmap(
    correlation_matrix,
    title,
    output_file
):

    number_of_variables = len(
        correlation_matrix.columns
    )

    fig, ax = plt.subplots(
        figsize=(16, 14),
        constrained_layout=True
    )

    fig.suptitle(
        title,
        fontsize=20,
        fontweight="bold"
    )

    mask = np.triu(
        np.ones_like(
            correlation_matrix,
            dtype=bool
        ),
        k=1
    )

    values = correlation_matrix.to_numpy()

    masked_values = np.ma.array(
        values,
        mask=mask | ~np.isfinite(values)
    )

    image = ax.imshow(
        masked_values,
        cmap="RdYlBu_r",
        vmin=-1,
        vmax=1,
        aspect="auto"
    )

    labels = correlation_matrix.columns.tolist()

    ax.set_xticks(range(number_of_variables))
    ax.set_yticks(range(number_of_variables))

    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right",
        fontsize=9
    )

    ax.set_yticklabels(
        labels,
        fontsize=9
    )

    ax.set_title(
        "Historical Weather and Air Quality Relationships",
        fontsize=12,
        pad=18
    )

    ax.set_xticks(
        np.arange(-0.5, number_of_variables, 1),
        minor=True
    )

    ax.set_yticks(
        np.arange(-0.5, number_of_variables, 1),
        minor=True
    )

    ax.grid(
        which="minor",
        color="white",
        linewidth=1.5
    )

    ax.tick_params(
        which="minor",
        bottom=False,
        left=False
    )

    for row in range(number_of_variables):

        for col in range(number_of_variables):

            value = values[row, col]

            if row >= col and np.isfinite(value):

                text_color = (
                    "white"
                    if abs(value) > 0.65
                    else "black"
                )

                ax.text(
                    col,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color=text_color
                )

    colorbar = fig.colorbar(
        image,
        ax=ax,
        fraction=0.035,
        pad=0.04
    )

    colorbar.set_label(
        "Correlation Coefficient"
    )

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)


# 7. SAVE PEARSON AND SPEARMAN REPORTS

pearson_corr.to_csv(pearson_csv)
spearman_corr.to_csv(spearman_csv)

save_correlation_heatmap(
    pearson_corr,
    "HISTORICAL PEARSON CORRELATION",
    pearson_image
)

save_correlation_heatmap(
    spearman_corr,
    "HISTORICAL SPEARMAN CORRELATION",
    spearman_image
)


# 8. DISPLAY STRONG CORRELATIONS

def display_strong_correlations(
    correlation_matrix,
    method
):

    pairs = correlation_matrix.where(
        np.tril(
            np.ones(correlation_matrix.shape),
            k=-1
        ).astype(bool)
    ).stack()

    strong = pairs[pairs.abs() >= 0.70]

    print(f"\nSTRONG {method} CORRELATIONS (|r| >= 0.70)")
    print("-" * 50)

    if strong.empty:
        print("No strong correlations found.")
    else:
        print(
            strong.sort_values(
                key=abs,
                ascending=False
            ).round(3)
        )


display_strong_correlations(
    pearson_corr,
    "PEARSON"
)

display_strong_correlations(
    spearman_corr,
    "SPEARMAN"
)


# 9. COMPLETION

print("\nSAVED REPORTS")
print("Pearson heatmap:", pearson_image)
print("Spearman heatmap:", spearman_image)
print("Pearson CSV:", pearson_csv)
print("Spearman CSV:", spearman_csv)

print("\nHISTORICAL CORRELATION ANALYSIS COMPLETED!")
