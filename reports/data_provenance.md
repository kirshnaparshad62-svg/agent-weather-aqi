# AgentWeather_AQI — Historical Data Provenance

## 1. Project Location

- City: Hyderabad, Sindh, Pakistan
- Timezone: Asia/Karachi (UTC+05:00)
- Historical collection period: 2022-08-10 to 2026-12-05
- Total records per extended dataset: 37,896 hourly timestamps

## 2. Data Sources

### ERA5 — Weather

- Provider: Open-Meteo Historical Weather API
- Model: ERA5
- Variables:
  - Temperature (`temperature_2m`)
  - Precipitation (`precipitation`)
- Native temporal resolution: Hourly
- Grid coordinates: 25.5, 68.25
- File: `data/raw/historical/extended/era5_extended.csv`

### CAMS — Air Quality

- Provider: Open-Meteo Air Quality API
- Domain: `cams_global`
- Variables:
  - US AQI (`us_aqi`)
  - PM2.5 (`pm2_5`)
- Native temporal resolution: 3-hourly
- API output resolution: Hourly
- Processing: Open-Meteo interpolates model data to hourly resolution.
- Approximate spatial resolution: 45 km
- Grid coordinates: 25.400002, 68.40001
- File: `data/raw/historical/extended/cams_extended.csv`

**Important:** Hourly CAMS records must not be interpreted as independent hourly observations.

### Historical Forecast — UV Index

- Provider: Open-Meteo Historical Forecast API
- Variable: UV Index (`uv_index`)
- Grid coordinates: 25.413004, 68.353195
- File: `data/raw/historical/extended/historical_forecast_extended.csv`

**Important:** Historical Forecast API values are historical model forecast data, not automatically verified historical observations.

**Model selection and collection note:**

The original extended collection script used `model_selection=best_match`, which is not the documented Open-Meteo parameter. The API likely ignored this parameter and used its default Best Match selection. This cannot be confirmed retrospectively from the saved CSV files alone.

The collection script has now been corrected to use the documented parameter `models=best_match`. Existing CSV files were not recollected or modified after this correction.

## 3. Data Validation

All three extended datasets passed the current structural validation checks:

- 37,896 records per dataset.
- Continuous hourly timestamps.
- No duplicate timestamps.
- No missing timestamps or values detected by the validation script.
- Timestamp indexes align across all three datasets.

These checks establish structural consistency but do not independently prove the accuracy of every source value.

## 4. Original vs Extended Comparison

The extended ERA5 and CAMS datasets were compared against their original historical datasets over 8,880 overlapping hours.

| Source | Variable | Exact matches | Differences |
|---|---|---:|---:|
| ERA5 | Temperature | 8,880 | 0 |
| ERA5 | Precipitation | 8,880 | 0 |
| CAMS | US AQI | 8,880 | 0 |
| CAMS | PM2.5 | 8,880 | 0 |

All four variables matched exactly over the overlapping period.

## 5. Spatial Limitations

The three sources use different grid coordinates:

| Source | Latitude | Longitude |
|---|---:|---:|
| ERA5 | 25.5 | 68.25 |
| CAMS | 25.400002 | 68.40001 |
| Historical Forecast | 25.413004 | 68.353195 |

These datasets represent nearby but different grid locations. Their values should not be described as measurements from one identical geographic point.

## 6. Modelling Considerations

- Document CAMS interpolation when preparing hourly forecasting targets.
- Avoid treating interpolated CAMS values as independent hourly measurements.
- Keep historical forecast data distinct from observational weather data.
- Record the model-selection configuration used for future data collection.
- Use chronological train, validation, and test splits.
- Prevent future information from entering historical forecasting features.
- Seek independent observational data for external model validation where available.

## 7. Original Data Preservation

Original historical CSV files are retained separately from the extended datasets.

No original dataset is overwritten by the extended collection process.

The model-selection correction did not modify or recollect existing extended CSV files.

---

**Status:** Historical data collection and initial structural validation completed. Further temporal-resolution, source-quality, and modelling checks remain necessary.