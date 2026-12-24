import unittest
import numpy as np
import pandas as pd
from src.forecasting.live_naive_baseline import (
    build_seasonal_naive_predictions,
)
class TestSeasonalNaiveBaseline(unittest.TestCase):
    def setUp(self):
        self.origin = pd.Timestamp("2026-12-22 00:00:00", tz="UTC")
        history_index = pd.date_range(
            end=self.origin, periods=24, freq="h"
        )
        future_index = pd.date_range(
            start=self.origin + pd.Timedelta(hours=1),
            periods=5,
            freq="h",
        )
        index = history_index.append(future_index)
        self.data = pd.DataFrame({
            "value": np.arange(len(index), dtype=float)
        }, index=index)
    def test_generates_24_horizons(self):
        result = build_seasonal_naive_predictions(
            self.data, self.origin, ["value"]
        )
        self.assertEqual(len(result), 24)
        self.assertEqual(result["horizon"].tolist(), list(range(1, 25)))
    def test_uses_exact_24_hour_seasonal_value(self):
        result = build_seasonal_naive_predictions(
            self.data, self.origin, ["value"]
        )
        # Horizon 1 uses origin minus 23 hours.
        self.assertEqual(result.iloc[0]["prediction"], 0.0)
        # Horizon 24 uses the observation at the forecast origin.
        self.assertEqual(result.iloc[23]["prediction"], 23.0)
    def test_future_observations_are_excluded(self):
        result = build_seasonal_naive_predictions(
            self.data, self.origin, ["value"]
        )
        self.assertTrue((result["target_time"] > self.origin).all())
        self.assertTrue((result["forecast_origin_time"] == self.origin).all())
        self.assertLess(result["prediction"].max(), 24.0)
    def test_missing_baseline_observation_raises_error(self):
        missing_time = self.origin - pd.Timedelta(hours=23)
        data = self.data.drop(index=missing_time)
        with self.assertRaisesRegex(ValueError, "Missing baseline observation"):
            build_seasonal_naive_predictions(
                data, self.origin, ["value"]
            )
    def test_invalid_baseline_value_raises_error(self):
        data = self.data.copy()
        baseline_time = self.origin - pd.Timedelta(hours=23)
        data.loc[baseline_time, "value"] = np.nan
        with self.assertRaisesRegex(ValueError, "Invalid baseline value"):
            build_seasonal_naive_predictions(
                data, self.origin, ["value"]
            )
if __name__ == "__main__":
    unittest.main()
