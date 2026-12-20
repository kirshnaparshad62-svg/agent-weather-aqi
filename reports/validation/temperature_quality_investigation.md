# ERA5 Temperature Quality Investigation

## 1. Objective

Investigate unusually large hourly temperature changes in the extended ERA5 dataset for Hyderabad, Sindh, Pakistan.

The purpose is to identify suspicious temporal patterns, compare them with alternative weather models, and define a safe quality-control policy without modifying the original dataset.

## 2. Dataset

- Source: Open-Meteo Historical Weather API
- Model: ERA5
- Location: Hyderabad, Sindh, Pakistan
- Requested coordinates: 25.3876, 68.3633
- Returned ERA5 grid coordinates: 25.5, 68.25
- Period: 2022-08-10 to 2026-12-05
- Records: 37,896 hourly timestamps
- Variable investigated: `temperature_2m`

## 3. Quality Flagging Method

A temperature change is flagged when:

`abs(current_temperature - previous_temperature) >= 5.0°C`

The comparison is between consecutive hourly records.

The original ERA5 dataset remains unchanged. Flags and calculated temperature changes are stored separately in:

`data/processed/quality/era5_temperature_quality_flags.csv`

### Flagging results

| Measurement | Count |
|---|---:|
| Total records | 37,896 |
| Flagged changes | 828 |
| Positive jumps | 700 |
| Negative drops | 128 |
| Threshold | 5.0°C |

## 4. Temporal Distribution

### By hour

| Local hour | Flagged changes |
|---|---:|
| 08:00 | 1 |
| 09:00 | 2 |
| 10:00 | 694 |
| 11:00 | 1 |
| 13:00 | 2 |
| 19:00 | 122 |
| 20:00 | 5 |
| 23:00 | 1 |

The strongest concentrations occur around 10:00 and 19:00.

### By year

| Year | Flagged changes |
|---|---:|
| 2022 | 62 |
| 2023 | 122 |
| 2024 | 176 |
| 2025 | 262 |
| 2026 | 206 |

The pattern occurs across multiple years rather than being limited to one isolated period.

## 5. Morning Temperature Investigation

Ten dates with some of the largest morning temperature increases were compared across ERA5, ERA5-Land, and ECMWF IFS.

### Results

| Model | Mean temperature increase at 10:00 |
|---|---:|
| ERA5 | 8.74°C |
| ERA5-Land | 3.90°C |
| ECMWF IFS | 3.80°C |

ERA5 showed an increase of at least 5°C on all ten selected dates.

The alternative models showed substantially smaller increases at 10:00.

This indicates a distinct morning temperature-change pattern in ERA5.

## 6. Evening Temperature Investigation

Ten dates containing large negative ERA5 temperature changes were compared across the same three models.

### Results

- ERA5 showed a 6.3–6.9°C temperature drop on each selected date.
- Nine dates showed the abrupt drop at 19:00.
- One date, 2026-05-26, showed the drop at 20:00.
- ERA5-Land and ECMWF IFS generally showed more gradual evening cooling.

### Example: 2025-03-31

| Model | Temperature change |
|---|---:|
| ERA5 | -6.6°C |
| ERA5-Land | -2.8°C |
| ECMWF IFS | -1.7°C |

This comparison supports the concern that ERA5 has unusually abrupt evening transitions on the selected dates.

## 7. Interpretation and Limitations

The investigation identifies recurring morning warming and evening cooling patterns in ERA5.

However, these findings do not prove that the ERA5 temperatures are incorrect.

Important limitations:

1. ERA5-Land is driven by ERA5 and is not a fully independent source.
2. ECMWF IFS is a separate model product, not ground-truth station data.
3. Model resolution, physical parameterizations, and temporal characteristics differ.
4. The ten-date comparisons are selected anomaly cases, not a random sample of all days.
5. A large hourly temperature change can sometimes represent a real atmospheric transition.

Therefore, these results should be treated as quality-control evidence, not definitive error detection.

## 8. Quality-Control Policy

The following policy is adopted for the project:

- Preserve the original ERA5 dataset.
- Retain the separate temperature quality-flag file.
- Do not automatically delete flagged records.
- Do not replace ERA5 values with alternative model values without independent justification.
- Keep the 5°C threshold documented as a screening threshold, not a universal physical limit.
- Investigate flagged observations before deciding whether they should be excluded from model training.
- Evaluate forecasting performance with and without flagged records when the modeling dataset is prepared.
- Never use future information when constructing forecasting features.

## 9. Supporting Files

| File | Purpose |
|---|---|
| `data/raw/historical/extended/era5_extended.csv` | Original extended ERA5 data |
| `data/processed/quality/era5_temperature_quality_flags.csv` | Hourly temperature quality flags |
| `reports/validation/temperature_model_comparison_summary.csv` | Morning model comparison summary |
| `reports/validation/temperature_anomaly_event_comparison.csv` | Detailed morning event comparison |
| `reports/validation/temperature_evening_anomaly_comparison.csv` | Evening model comparison |

## 10. Conclusion

The extended ERA5 temperature dataset passes structural validation, but the temporal investigation identifies recurring large hourly temperature changes, particularly around 10:00 and 19:00 local time.

These patterns warrant further consideration during modeling.

**Current status:** Temperature anomaly screening and comparative investigation completed. Original data preserved. Final decisions about training-data exclusions remain pending.

The next stage is to continue the remaining historical data-quality checks before finalizing the forecasting dataset.