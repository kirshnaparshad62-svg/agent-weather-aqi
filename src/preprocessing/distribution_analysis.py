
import pandas as pd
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

output_file = output_folder / "distribution_analysis.png"


# ==================================================
# 2. LOAD DATA
# ==================================================

df = pd.read_csv(input_file)

variables = {
    "temperature_2m": {
        "name": "Temperature",
        "unit": "°C",
        "color": "#E07A5F"
    },
    "us_aqi": {
        "name": "US AQI",
        "unit": "AQI",
        "color": "#457B9D"
    },
    "pm2_5": {
        "name": "PM2.5",
        "unit": "µg/m³",
        "color": "#2A9D8F"
    }
}


# ==================================================
# 3. CREATE FIGURE
# ==================================================

plt.close("all")

fig, axes = plt.subplots(
    nrows=3,
    ncols=3,
    figsize=(18, 18),
    constrained_layout=True,
    gridspec_kw={
        "width_ratios": [1.3, 1.1, 0.9]
    }
)

fig.suptitle(
    "DISTRIBUTION ANALYSIS",
    fontsize=22,
    fontweight="bold"
)


# ==================================================
# 4. ANALYZE EACH VARIABLE
# ==================================================

for row, (column, details) in enumerate(variables.items()):

    values = df[column].dropna()

    name = details["name"]
    unit = details["unit"]
    color = details["color"]

    # Statistical calculations
    mean = values.mean()
    median = values.median()
    minimum = values.min()
    maximum = values.max()
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    # Select axes
    ax_hist = axes[row, 0]
    ax_box = axes[row, 1]
    ax_table = axes[row, 2]


    # ----------------------------------------------
    # A. HISTOGRAM
    # ----------------------------------------------

    ax_hist.hist(
        values,
        bins=15,
        color=color,
        edgecolor="white",
        linewidth=1.2,
        alpha=0.9
    )

    ax_hist.axvline(
        mean,
        color="#E76F51",
        linestyle="--",
        linewidth=2,
        label=f"Mean: {mean:.1f}"
    )

    ax_hist.axvline(
        median,
        color="#264653",
        linestyle="-",
        linewidth=2,
        label=f"Median: {median:.1f}"
    )

    ax_hist.set_title(
        f"{name} Distribution",
        fontsize=12,
        fontweight="bold",
        pad=12
    )

    ax_hist.set_xlabel(
        f"{name} ({unit})",
        fontsize=10
    )

    ax_hist.set_ylabel(
        "Frequency",
        fontsize=10
    )

    ax_hist.legend(
        fontsize=8,
        frameon=False
    )

    ax_hist.grid(
        axis="y",
        alpha=0.2
    )

    ax_hist.spines["top"].set_visible(False)
    ax_hist.spines["right"].set_visible(False)


    # ----------------------------------------------
    # B. BOX PLOT
    # ----------------------------------------------

    ax_box.boxplot(
        values,
        orientation="horizontal",
        patch_artist=True,
        widths=0.4,
        boxprops={
            "facecolor": color,
            "alpha": 0.7
        },
        medianprops={
            "color": "#17252A",
            "linewidth": 2.5
        },
        whiskerprops={
            "color": "#555555"
        },
        capprops={
            "color": "#555555"
        },
        flierprops={
            "marker": "o",
            "markerfacecolor": "#E76F51",
            "markeredgecolor": "white",
            "markersize": 5
        }
    )

    ax_box.set_title(
        "Box Plot",
        fontsize=12,
        fontweight="bold",
        pad=12
    )

    ax_box.set_xlabel(
        f"{name} ({unit})",
        fontsize=10
    )

    ax_box.set_yticks([])

    ax_box.grid(
        axis="x",
        alpha=0.2
    )

    ax_box.spines["top"].set_visible(False)
    ax_box.spines["right"].set_visible(False)
    ax_box.spines["left"].set_visible(False)


    # ----------------------------------------------
    # C. STATISTICAL SUMMARY TABLE
    # ----------------------------------------------

    ax_table.axis("off")

    ax_table.set_title(
        "Statistical Summary",
        fontsize=12,
        fontweight="bold",
        pad=12
    )

    table_data = [
        ["Observations", f"{len(values)}"],
        ["Minimum", f"{minimum:.2f} {unit}"],
        ["Maximum", f"{maximum:.2f} {unit}"],
        ["Mean", f"{mean:.2f} {unit}"],
        ["Median", f"{median:.2f} {unit}"],
        ["Q1", f"{q1:.2f} {unit}"],
        ["Q3", f"{q3:.2f} {unit}"],
        ["IQR", f"{iqr:.2f} {unit}"]
    ]

    table = ax_table.table(
        cellText=table_data,
        colLabels=["Metric", "Value"],
        cellLoc="left",
        colWidths=[0.48, 0.52],
        loc="center"
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.8)

    for (r, c), cell in table.get_celld().items():

        cell.set_edgecolor("#DDDDDD")

        if r == 0:
            cell.set_facecolor("#EAEAEA")
            cell.set_text_props(weight="bold")

        else:
            cell.set_facecolor("#FFFFFF")


# ==================================================
# 5. SAVE FINAL VISUALIZATION
# ==================================================

fig.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print("\nDistribution analysis completed.")
print("Output file:", output_file)
