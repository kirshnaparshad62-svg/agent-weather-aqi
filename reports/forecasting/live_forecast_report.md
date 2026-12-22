# 24-Hour Weather and Air Quality Forecast

**Forecast origin:** 2026-12-22 00:00 PKT
**Forecast period:** 2026-12-22 01:00 to 2026-12-23 00:00 (Asia/Karachi)
**Forecast type:** Experimental hybrid forecast

## Forecast

| Hour | Local time | US AQI | PM2.5 | Temp °C | Rain mm | Rain % | Humidity % | UV | Wind speed | Wind direction |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 2026-12-22 01:00 | 96.0 | 35.6 | 18.7 | 0.00 | 0.0 | 55.4 | 0.00 | 9.12 | WSW (250.0°) |
| 2 | 2026-12-22 02:00 | 96.0 | 30.7 | 18.6 | 0.00 | 0.0 | 60.1 | 0.00 | 9.10 | WSW (251.2°) |
| 3 | 2026-12-22 03:00 | 96.2 | 27.3 | 18.7 | 0.00 | 0.0 | 64.0 | 0.00 | 8.92 | W (266.2°) |
| 4 | 2026-12-22 04:00 | 96.6 | 24.8 | 18.6 | 0.00 | 0.0 | 65.1 | 0.00 | 8.97 | WNW (296.6°) |
| 5 | 2026-12-22 05:00 | 97.1 | 24.3 | 18.2 | 0.00 | 0.0 | 65.9 | 0.00 | 9.11 | NNW (335.6°) |
| 6 | 2026-12-22 06:00 | 97.7 | 23.6 | 17.1 | 0.00 | 0.0 | 66.4 | 0.00 | 9.37 | N (350.2°) |
| 7 | 2026-12-22 07:00 | 98.3 | 25.4 | 16.5 | 0.00 | 0.0 | 64.9 | 0.00 | 9.70 | N (357.6°) |
| 8 | 2026-12-22 08:00 | 99.0 | 29.8 | 16.7 | 0.00 | 0.0 | 61.3 | 0.15 | 10.01 | N (3.5°) |
| 9 | 2026-12-22 09:00 | 100.0 | 37.8 | 18.1 | 0.00 | 0.0 | 54.5 | 0.90 | 10.18 | N (5.7°) |
| 10 | 2026-12-22 10:00 | 101.5 | 42.5 | 19.9 | 0.00 | 0.0 | 44.1 | 1.90 | 10.53 | N (5.6°) |
| 11 | 2026-12-22 11:00 | 103.4 | 38.4 | 22.2 | 0.00 | 0.0 | 38.9 | 2.95 | 10.99 | N (6.0°) |
| 12 | 2026-12-22 12:00 | 105.3 | 32.6 | 23.7 | 0.00 | 0.0 | 33.5 | 3.70 | 11.51 | N (9.3°) |
| 13 | 2026-12-22 13:00 | 106.7 | 29.5 | 24.7 | 0.00 | 0.0 | 28.5 | 3.95 | 11.91 | N (6.9°) |
| 14 | 2026-12-22 14:00 | 107.4 | 28.3 | 25.3 | 0.00 | 0.0 | 27.6 | 3.65 | 12.12 | N (1.0°) |
| 15 | 2026-12-22 15:00 | 107.9 | 27.8 | 25.4 | 0.00 | 0.0 | 28.5 | 2.80 | 12.13 | N (352.9°) |
| 16 | 2026-12-22 16:00 | 108.5 | 28.7 | 25.1 | 0.00 | 0.0 | 30.2 | 1.75 | 12.04 | NNW (346.9°) |
| 17 | 2026-12-22 17:00 | 109.5 | 28.8 | 24.2 | 0.00 | 0.0 | 32.7 | 0.70 | 11.69 | NNW (340.8°) |
| 18 | 2026-12-22 18:00 | 110.5 | 32.2 | 22.2 | 0.00 | 0.0 | 37.9 | 0.10 | 11.30 | NNW (326.3°) |
| 19 | 2026-12-22 19:00 | 111.0 | 34.6 | 21.0 | 0.00 | 0.0 | 46.3 | 0.00 | 11.03 | NNW (326.3°) |
| 20 | 2026-12-22 20:00 | 111.0 | 36.8 | 20.0 | 0.00 | 0.0 | 50.7 | 0.00 | 10.97 | NNW (333.4°) |
| 21 | 2026-12-22 21:00 | 111.0 | 38.5 | 19.0 | 0.00 | 0.0 | 53.6 | 0.00 | 11.06 | N (4.3°) |
| 22 | 2026-12-22 22:00 | 111.1 | 38.3 | 18.1 | 0.00 | 0.0 | 57.2 | 0.00 | 11.22 | NNE (18.0°) |
| 23 | 2026-12-22 23:00 | 111.2 | 36.2 | 17.1 | 0.00 | 0.0 | 58.7 | 0.00 | 11.36 | N (357.5°) |
| 24 | 2026-12-23 00:00 | 111.1 | 33.4 | 16.3 | 0.00 | 0.0 | 61.5 | 0.00 | 11.41 | N (357.6°) |

## Forecast methods

| Variable | Method |
|---|---|
| US AQI | `full_retrospective_ridge` |
| PM2.5 | `seasonal_naive_24h` |
| Temperature | `seasonal_naive_24h` |
| Precipitation | `seasonal_naive_24h` |
| Rain probability | `seasonal_naive_24h` |
| Relative humidity | `full_retrospective_ridge` |
| UV index | `seasonal_naive_24h` |
| Wind speed | `full_retrospective_ridge` |
| Wind direction (sine) | `seasonal_naive_24h` |
| Wind direction (cosine) | `seasonal_naive_24h` |

## Validation checks

- PASS — US AQI non-negative
- PASS — PM2.5 non-negative
- PASS — Precipitation non-negative
- PASS — Rain probability within 0-100
- PASS — Humidity within 0-100
- PASS — UV non-negative
- PASS — Wind speed non-negative
- PASS — Wind direction vector valid

- Wind direction vector magnitude: 1.000 to 1.000

## Important limitations

- This is an experimental forecast, not an operationally validated product.
- Ridge models were selected using historical validation, but historical feature availability and live-versus-training data-source differences remain concerns.
- Seasonal-naive predictions use the observed value from 24 hours before each target time.
- Zero rainfall and rain probability predictions do not guarantee dry weather; they reflect the previous day's corresponding hours.
- Wind direction is derived from the seasonal-naive sine and cosine components.
- Wind speed units follow the source API configuration; they are not assumed here.
- Predictions are reported without silently clipping or modifying model outputs.

## Output files

- Detailed CSV: `data\processed\live\hybrid_predictions_enriched.csv`
- Hybrid source: `data\processed\live\hybrid_predictions.csv`
