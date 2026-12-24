import unittest
import pandas as pd
from src.forecasting.validate_hybrid_forecast import (
    TARGETS,
    validate_hybrid_predictions,
)
class TestHybridValidation(unittest.TestCase):
    def setUp(self):
        rows = []
        for horizon in range(1, 25):
            values = {
                "us_aqi": 80,
                "pm2_5": 25,
                "temperature_2m": 30,
                "precipitation": 0.1,
                "precipitation_probability": 20,
                "relative_humidity_2m": 60,
                "uv_index": 5,
                "wind_speed_10m": 10,
                "wind_direction_sin": 0.6,
                "wind_direction_cos": 0.8,
            }
            for variable in TARGETS:
                rows.append({
                    "horizon": horizon,
                    "variable": variable,
                    "prediction": values[variable],
                })
        self.data = pd.DataFrame(rows)
    def test_valid_forecast_passes_all_checks(self):
        checks, magnitude = validate_hybrid_predictions(self.data)
        self.assertTrue(all(checks.values()))
        self.assertEqual(len(magnitude), 24)
    def test_negative_aqi_fails(self):
        data = self.data.copy()
        data.loc[
            (data["horizon"] == 1) & (data["variable"] == "us_aqi"),
            "prediction",
        ] = -1
        checks, _ = validate_hybrid_predictions(data)
        self.assertFalse(checks["US AQI non-negative"])
    def test_probability_above_100_fails(self):
        data = self.data.copy()
        data.loc[
            data["variable"] == "precipitation_probability",
            "prediction",
        ] = 110
        checks, _ = validate_hybrid_predictions(data)
        self.assertFalse(checks["Rain probability within 0-100"])
    def test_invalid_wind_vector_fails(self):
        data = self.data.copy()
        data.loc[
            data["variable"] == "wind_direction_sin",
            "prediction",
        ] = 2.0
        checks, _ = validate_hybrid_predictions(data)
        self.assertFalse(
            checks["Wind direction vector magnitude within 0.8-1.2"]
        )
    def test_duplicate_prediction_is_rejected(self):
        data = pd.concat([self.data, self.data.iloc[[0]]])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            validate_hybrid_predictions(data)
    def test_missing_target_is_rejected(self):
        data = self.data[
            self.data["variable"] != "pm2_5"
        ]
        with self.assertRaisesRegex(ValueError, "Unexpected or missing"):
            validate_hybrid_predictions(data)
    def test_missing_horizon_is_rejected(self):
        data = self.data[self.data["horizon"] != 24]
        with self.assertRaisesRegex(ValueError, "horizons 1-24"):
            validate_hybrid_predictions(data)
if __name__ == "__main__":
    unittest.main()
