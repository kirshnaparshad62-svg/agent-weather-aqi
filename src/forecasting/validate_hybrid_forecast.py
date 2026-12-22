import numpy as np
import pandas as pd
df = pd.read_csv("data/processed/live/hybrid_predictions.csv")
wide = df.pivot(
    index="horizon",
    columns="variable",
    values="prediction",
)
checks = {
    "US AQI non-negative": (wide["us_aqi"] >= 0).all(),
    "PM2.5 non-negative": (wide["pm2_5"] >= 0).all(),
    "Temperature finite": np.isfinite(wide["temperature_2m"]).all(),
    "Precipitation non-negative": (wide["precipitation"] >= 0).all(),
    "Rain probability within 0-100": wide["precipitation_probability"].between(0, 100).all(),
    "Humidity within 0-100": wide["relative_humidity_2m"].between(0, 100).all(),
    "UV non-negative": (wide["uv_index"] >= 0).all(),
    "Wind speed non-negative": (wide["wind_speed_10m"] >= 0).all(),
}
magnitude = np.sqrt(
    wide["wind_direction_sin"] ** 2
    + wide["wind_direction_cos"] ** 2
)
print("PHYSICAL VALIDATION")
print("=" * 45)
for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'}: {name}")
print("\nWIND DIRECTION VECTOR MAGNITUDE")
print(magnitude.describe().round(4).to_string())
print("\nVectors outside 0.8-1.2:", ((magnitude < 0.8) | (magnitude > 1.2)).sum())
print("\nOverall checks passed:", all(checks.values()))
