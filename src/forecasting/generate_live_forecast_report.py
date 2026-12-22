import numpy as np
import pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data/processed/live/hybrid_predictions.csv"
CSV_OUTPUT = ROOT / "data/processed/live/hybrid_predictions_enriched.csv"
REPORT_OUTPUT = ROOT / "reports/forecasting/live_forecast_report.md"
df = pd.read_csv(INPUT)
required = {
    "forecast_origin_time", "target_time", "horizon",
    "variable", "prediction", "method",
}
if not required.issubset(df.columns):
    raise ValueError(f"Missing columns: {required - set(df.columns)}")
for col in ["forecast_origin_time", "target_time"]:
    df[col] = pd.to_datetime(df[col], utc=True, errors="raise")
variables = [
    "us_aqi", "pm2_5", "temperature_2m", "precipitation",
    "precipitation_probability", "relative_humidity_2m",
    "uv_index", "wind_speed_10m",
    "wind_direction_sin", "wind_direction_cos",
]
if len(df) != 240:
    raise ValueError(f"Expected 240 predictions; found {len(df)}")
if df["forecast_origin_time"].nunique() != 1:
    raise ValueError("Multiple forecast origins found.")
if set(df["variable"]) != set(variables):
    raise ValueError("Unexpected or missing forecast variables.")
if df.duplicated(["horizon", "variable"]).any():
    raise ValueError("Duplicate horizon-variable combinations.")
if set(df["horizon"]) != set(range(1, 25)):
    raise ValueError("Expected horizons 1 through 24.")
if not np.isfinite(df["prediction"]).all():
    raise ValueError("Non-finite predictions found.")
wide = df.pivot(
    index="horizon",
    columns="variable",
    values="prediction",
).sort_index()
methods = df.groupby("variable")["method"].unique().to_dict()
# Convert sine/cosine components to compass direction.
sin_values = wide["wind_direction_sin"].to_numpy()
cos_values = wide["wind_direction_cos"].to_numpy()
magnitude = np.sqrt(sin_values**2 + cos_values**2)
if (magnitude < 1e-8).any():
    raise ValueError("Cannot calculate direction from a zero-length vector.")
direction = np.degrees(np.arctan2(sin_values, cos_values)) % 360
compass_points = [
    "N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
    "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW",
]
compass = [
    compass_points[int(round(value / 22.5)) % 16]
    for value in direction
]
origin_utc = df["forecast_origin_time"].iloc[0]
origin_local = origin_utc.tz_convert("Asia/Karachi")
forecast = pd.DataFrame({
    "horizon_hours": wide.index,
    "forecast_time_local": [
        t.tz_convert("Asia/Karachi").strftime("%Y-%m-%d %H:%M")
        for t in (
            df.drop_duplicates("horizon")
            .sort_values("horizon")["target_time"]
        )
    ],
    "us_aqi": wide["us_aqi"].values,
    "pm2_5": wide["pm2_5"].values,
    "temperature_2m_C": wide["temperature_2m"].values,
    "precipitation_mm": wide["precipitation"].values,
    "rain_probability_percent": wide["precipitation_probability"].values,
    "humidity_percent": wide["relative_humidity_2m"].values,
    "uv_index": wide["uv_index"].values,
    "wind_speed_kmh": wide["wind_speed_10m"].values,
    "wind_direction_degrees": direction,
    "wind_direction_compass": compass,
})
CSV_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
REPORT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
forecast.to_csv(CSV_OUTPUT, index=False, float_format="%.3f")
# Physical checks for the report.
checks = {
    "US AQI non-negative": (wide["us_aqi"] >= 0).all(),
    "PM2.5 non-negative": (wide["pm2_5"] >= 0).all(),
    "Precipitation non-negative": (wide["precipitation"] >= 0).all(),
    "Rain probability within 0-100": wide["precipitation_probability"].between(0, 100).all(),
    "Humidity within 0-100": wide["relative_humidity_2m"].between(0, 100).all(),
    "UV non-negative": (wide["uv_index"] >= 0).all(),
    "Wind speed non-negative": (wide["wind_speed_10m"] >= 0).all(),
    "Wind direction vector valid": ((magnitude >= 0.8) & (magnitude <= 1.2)).all(),
}
lines = [
    "# 24-Hour Weather and Air Quality Forecast",
    "",
    f"**Forecast origin:** {origin_local.strftime('%Y-%m-%d %H:%M %Z')}",
    f"**Forecast period:** {forecast['forecast_time_local'].iloc[0]} to {forecast['forecast_time_local'].iloc[-1]} (Asia/Karachi)",
    "**Forecast type:** Experimental hybrid forecast",
    "",
    "## Forecast",
    "",
    "| Hour | Local time | US AQI | PM2.5 | Temp °C | Rain mm | Rain % | Humidity % | UV | Wind speed | Wind direction |",
    "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
]
for _, row in forecast.iterrows():
    lines.append(
        f"| {int(row['horizon_hours'])} "
        f"| {row['forecast_time_local']} "
        f"| {row['us_aqi']:.1f} "
        f"| {row['pm2_5']:.1f} "
        f"| {row['temperature_2m_C']:.1f} "
        f"| {row['precipitation_mm']:.2f} "
        f"| {row['rain_probability_percent']:.1f} "
        f"| {row['humidity_percent']:.1f} "
        f"| {row['uv_index']:.2f} "
        f"| {row['wind_speed_kmh']:.2f} "
        f"| {row['wind_direction_compass']} ({row['wind_direction_degrees']:.1f}°) |"
    )
lines += [
    "",
    "## Forecast methods",
    "",
    "| Variable | Method |",
    "|---|---|",
]
display_names = {
    "us_aqi": "US AQI",
    "pm2_5": "PM2.5",
    "temperature_2m": "Temperature",
    "precipitation": "Precipitation",
    "precipitation_probability": "Rain probability",
    "relative_humidity_2m": "Relative humidity",
    "uv_index": "UV index",
    "wind_speed_10m": "Wind speed",
    "wind_direction_sin": "Wind direction (sine)",
    "wind_direction_cos": "Wind direction (cosine)",
}
for variable in variables:
    method = methods[variable][0]
    lines.append(f"| {display_names[variable]} | `{method}` |")
lines += [
    "",
    "## Validation checks",
    "",
]
for name, passed in checks.items():
    lines.append(f"- {'PASS' if passed else 'FAIL'} — {name}")
lines += [
    "",
    f"- Wind direction vector magnitude: {magnitude.min():.3f} to {magnitude.max():.3f}",
    "",
    "## Important limitations",
    "",
    "- This is an experimental forecast, not an operationally validated product.",
    "- Ridge models were selected using historical validation, but historical feature availability and live-versus-training data-source differences remain concerns.",
    "- Seasonal-naive predictions use the observed value from 24 hours before each target time.",
    "- Zero rainfall and rain probability predictions do not guarantee dry weather; they reflect the previous day's corresponding hours.",
    "- Wind direction is derived from the seasonal-naive sine and cosine components.",
    "- Wind speed units follow the source API configuration; they are not assumed here.",
    "- Predictions are reported without silently clipping or modifying model outputs.",
    "",
    "## Output files",
    "",
    f"- Detailed CSV: `{CSV_OUTPUT.relative_to(ROOT)}`",
    f"- Hybrid source: `{INPUT.relative_to(ROOT)}`",
    "",
]
REPORT_OUTPUT.write_text("\n".join(lines), encoding="utf-8")
print("FORECAST REPORT CREATED")
print("=" * 45)
print("Forecast origin:", origin_local)
print("Forecast rows:", len(forecast))
print("Physical checks passed:", sum(checks.values()), "/", len(checks))
print("CSV:", CSV_OUTPUT)
print("Report:", REPORT_OUTPUT)
print("\nPREVIEW")
print(forecast.head(5).round(2).to_string(index=False))
print("\nSUCCESS")
