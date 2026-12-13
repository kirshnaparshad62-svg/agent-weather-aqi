
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


# ==================================================
# 1. PROJECT PATHS
# ==================================================

project_root = Path(__file__).resolve().parents[2]

input_file = (
    project_root
    / "data"
    / "processed"
    / "weather_aqi_merged.csv"
)

output_folder = project_root / "reports"
output_folder.mkdir(parents=True, exist_ok=True)

output_file = output_folder / "correlation_analysis.png"


# ==================================================
# 2. LOAD DATA
# ==================================================

df = pd.read_csv(input_file)

# Keep numeric columns only
numeric_df = df.select_dtypes(include="number")

print("\nDataset shape:", df.shape)
print("Numeric variables:", len(numeric_df.columns))


# ==================================================
# 3. CHECK CONSTANT COLUMNS
# ==================================================

constant_columns = [
    column
    for column in numeric_df.columns
    if numeric_df[column].nunique() <= 1
]

print("\nConstant columns:")
print(constant_columns)

# Remove constant columns because
# their correlation cannot be calculated
numeric_df = numeric_df.drop(
    columns=constant_columns
)


# ==================================================
# 4. CALCULATE CORRELATION
# ==================================================

correlation_matrix = numeric_df.corr(
    method="pearson"
)

print("\nCorrelation matrix:")
print(correlation_matrix.round(2))


# ==================================================
# 5. PREPARE HEATMAP
# ==================================================

number_of_variables = len(correlation_matrix.columns)

fig, ax = plt.subplots(
    figsize=(16, 14),
    constrained_layout=True
)

fig.suptitle(
    "CORRELATION ANALYSIS",
    fontsize=22,
    fontweight="bold"
)

# Mask upper triangle
mask = np.triu(
    np.ones_like(correlation_matrix, dtype=bool),
    k=1
)

correlation_values = correlation_matrix.to_numpy()

masked_values = np.ma.array(
    correlation_values,
    mask=mask | ~np.isfinite(correlation_values)
)

# Draw heatmap
image = ax.imshow(
    masked_values,
    cmap="RdYlBu_r",
    vmin=-1,
    vmax=1,
    aspect="auto"
)

# Variable labels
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
    "Pearson Correlation Between Weather and Air Quality Variables",
    fontsize=12,
    pad=18
)

# Add cell borders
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
    linestyle="-",
    linewidth=1.5
)

ax.tick_params(
    which="minor",
    bottom=False,
    left=False
)


# ==================================================
# 6. ADD CORRELATION VALUES
# ==================================================

for row in range(number_of_variables):

    for col in range(number_of_variables):

        value = correlation_values[row, col]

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


# ==================================================
# 7. ADD COLOR SCALE
# ==================================================

colorbar = fig.colorbar(
    image,
    ax=ax,
    fraction=0.035,
    pad=0.04
)

colorbar.set_label(
    "Correlation Coefficient",
    fontsize=10
)


# ==================================================
# 8. SAVE VISUALIZATION
# ==================================================

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.show()


# ==================================================
# 9. DISPLAY STRONG CORRELATIONS
# ==================================================

correlation_pairs = correlation_matrix.where(
    np.tril(
        np.ones(correlation_matrix.shape),
        k=-1
    ).astype(bool)
).stack()

strong_correlations = correlation_pairs[
    correlation_pairs.abs() >= 0.70
]

print("\nStrong correlations (absolute value >= 0.70):")

if strong_correlations.empty:
    print("No strong correlations found.")

else:
    print(
        strong_correlations.sort_values(
            key=abs,
            ascending=False
        ).round(3)
    )


print("\nCorrelation analysis completed.")
print("Chart saved at:", output_file)
