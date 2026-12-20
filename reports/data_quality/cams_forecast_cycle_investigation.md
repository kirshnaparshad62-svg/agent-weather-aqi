# CAMS Forecast Cycle Investigation
## 1. Objective
Investigate the availability and consistency of CAMS Global PM2.5 forecast cycles (00Z and 12Z) across multiple years.
The purpose was to determine whether forecast cycles can be treated as interchangeable or whether they should be preserved as separate forecast runs.
This investigation evaluates cycle consistency, not forecast accuracy.
## 2. Data Source
- Dataset: CAMS Global Atmospheric Composition Forecasts
- Variable: Particulate matter 2.5 µm (PM2.5)
- Parameter: `pm2p5` (GRIB parameter ID 210073)
- Original unit: kg/m³
- Converted unit: µg/m³ (multiplication by 1,000,000,000)
- Forecast cycles: 00Z and 12Z
- Forecast lead times: 0–24 hours
- Forecast grid: regular latitude-longitude
- Extracted grid point: 25.6°N, 68.4°E
- Approximate distance from the historical CAMS target grid: 22.24 km
## 3. Sampling Design
Thirty dates were selected across five years:
- 2022: 6 dates
- 2023: 6 dates
- 2024: 6 dates
- 2025: 6 dates
- 2026: 6 dates
Both 00Z and 12Z forecast cycles were collected for each date.
Total forecast runs: 60
Forecast messages per run: 25
Total extracted records: 1,500
The sample contains six selected dates per year. It is not a random sample, a complete monthly sample, or an exhaustive representation of all seasons and atmospheric conditions.
## 4. Data Collection and Validation
Availability audit:
`reports/data_quality/cams_forecast_availability_30_dates.csv`
Extraction script:
`src/data_collection/extract_cams_forecast_30_dates.py`
Extraction dataset:
`data/processed/forecast/cams_pm25_forecast_30_dates.csv`
Extraction validation:
`reports/data_quality/cams_pm25_forecast_30_dates_validation.csv`
Validation results:
- 60 of 60 forecast runs passed.
- Each run contained 25 lead hours.
- 1,500 records were extracted.
- No missing PM2.5 values.
- No negative PM2.5 values.
- No duplicate run-time and lead-time combinations.
- 30 unique forecast dates.
- Both 00Z and 12Z cycles were available for every sampled date.
- Extracted coordinates remained constant at 25.6°N, 68.4°E.
These checks establish structural availability and data integrity. They do not establish forecast accuracy or historical operational availability.
## 5. Cycle Comparison Methodology
Comparison script:
`src/data_collection/compare_cams_30_dates.py`
Detailed comparison:
`reports/data_quality/cams_30_dates_cycle_comparison.csv`
Daily summary:
`reports/data_quality/cams_30_dates_cycle_summary.csv`
For each date, the following forecast periods were paired:
- 00Z cycle: lead hours 12–24.
- 12Z cycle: lead hours 0–12.
The forecasts were matched using identical valid timestamps.
This produced 13 paired valid hours per date:
30 dates × 13 hours = 390 paired comparisons.
The following statistics were calculated:
- Mean absolute difference
- Maximum absolute difference
- Signed mean difference (12Z minus 00Z)
- Number of hours with absolute difference above 5 µg/m³
- Number of hours with absolute difference above 10 µg/m³
- Pearson correlation between cycles
The paired forecasts have different lead times. Therefore, this comparison measures disagreement between cycles at matching valid times, not a controlled comparison of equal-lead forecasts.
## 6. Overall Results
| Metric | Result |
|---|---:|
| Paired valid hours | 390 |
| Overall correlation | 0.950 |
| Mean absolute difference | 4.373 µg/m³ |
| Maximum absolute difference | 25.638 µg/m³ |
| Mean signed difference (12Z − 00Z) | -0.224 µg/m³ |
| Hours above 5 µg/m³ difference | 110 |
| Hours above 10 µg/m³ difference | 48 |
Approximately 28.2% of paired hours differed by more than 5 µg/m³, and 12.3% differed by more than 10 µg/m³.
The small overall signed difference does not imply close agreement. Positive and negative differences can cancel each other.
Similarly, high correlation does not guarantee small absolute differences.
## 7. Year-wise Results
| Year | Paired hours | Mean absolute difference | Maximum difference | Mean signed difference |
|---|---:|---:|---:|---:|
| 2022 | 78 | 3.790 | 15.511 | +0.268 |
| 2023 | 78 | 7.992 | 25.638 | +1.275 |
| 2024 | 78 | 2.235 | 7.277 | +0.550 |
| 2025 | 78 | 4.766 | 22.356 | -1.251 |
| 2026 | 78 | 3.083 | 10.680 | -1.961 |
2023 showed the largest average cycle disagreement. 2024 showed the smallest average disagreement.
Large individual differences also occurred in 2025 and 2026. These results demonstrate variation across sampled dates and years, but do not establish a long-term trend.
## 8. Interpretation
The pooled overall correlation of 0.950 was calculated across all 390 paired observations. It does not imply consistent agreement on every sampled date. Daily correlations varied considerably, including negative correlations on some dates.
However, the absolute differences show that the cycles are not always numerically interchangeable.
The investigation also found that:
- Some dates showed close agreement.
- Some dates showed substantial disagreement.
- The direction and magnitude of disagreement varied.
- A near-zero overall signed difference concealed meaningful positive and negative differences.
- No single cycle was consistently superior across all sampled dates.
These findings support retaining forecast-cycle identity in the research dataset.
## 9. Limitations
1. Thirty selected dates do not represent every day, season, or atmospheric event.
2. The comparison uses one extracted forecast grid point.
3. The forecast cycles have different lead times at matching valid timestamps.
4. The historical CAMS API is not independent ground truth.
5. The historical CAMS and ADS forecast grid points differ spatially.
6. Cycle disagreement alone cannot establish which forecast is more accurate.
7. Structural availability does not prove that these forecasts were operationally accessible at the historical issue time.
## 10. Research Decisions
The following decisions are adopted:
1. Preserve 00Z and 12Z cycles as separate forecast runs.
2. Do not average the two cycles.
3. Do not select one cycle as universally superior.
4. Do not apply a bias correction based on this investigation.
5. Preserve forecast run time, valid time, and lead time separately.
6. Treat cycle disagreement as a forecast uncertainty diagnostic.
7. Do not interpret cycle disagreement as forecast error without an independent reference.
## 11. Conclusion
The 30-date investigation successfully established structural availability and extracted 1,500 CAMS PM2.5 forecast records across 60 forecast runs.
The 390 paired valid-time comparisons revealed generally strong correlation but meaningful numerical disagreement on a substantial minority of paired hours.
The research dataset should preserve both forecast cycles independently.
This bounded investigation is considered complete. Further cycle analysis should only be reopened if a specific issue arises during forecasting model development or evaluation.
The next project priority is to establish a defensible 24-hour forecasting evaluation using clearly defined forecast origins, lead times, input availability, baselines, and evaluation targets.
