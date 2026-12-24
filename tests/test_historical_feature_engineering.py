import unittest
import numpy as np
import pandas as pd
from src.preprocessing.historical_feature_engineering import (
    BASE_VARIABLES,
    TARGET_VARIABLES,
    build_forecasting_features,
)
def make_input(rows=80):
    times = pd.date_range(
        "2026-01-01",
        periods=rows,
        freq="h",
        tz="UTC",
    )
    data = {"time": times}
    for index, column in enumerate(BASE_VARIABLES):
        data[column] = (
            np.arange(rows, dtype=float) + index * 100
        )
    data["precipitation_probability"] = np.full(rows, 50.0)
    data["uv_index"] = np.full(rows, 3.0)
    data["wind_direction_10m"] = np.full(rows, 90.0)
    return pd.DataFrame(data)
class TestHistoricalFeatureEngineering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = make_input()
        cls.result = build_forecasting_features(cls.source)
    def row_at(self, timestamp):
        matches = self.result.loc[
            self.result["forecast_origin_time"] == timestamp
        ]
        self.assertEqual(len(matches), 1)
        return matches.iloc[0]
    def test_expected_feature_and_target_counts(self):
        feature_columns = [
            c for c in self.result.columns
            if c not in ["forecast_origin_time"]
            and not c.startswith("target_")
        ]
        target_values = [
            c for c in self.result.columns
            if c.startswith("target_")
            and not c.startswith("target_time_")
        ]
        target_times = [
            c for c in self.result.columns
            if c.startswith("target_time_")
        ]
        self.assertEqual(len(feature_columns), 235)
        self.assertEqual(len(target_values), 240)
        self.assertEqual(len(target_times), 24)
    def test_lag_uses_past_observation(self):
        origin = self.source.loc[30, "time"].tz_convert(
            "Asia/Karachi"
        )
        row = self.row_at(origin)
        expected = self.source.loc[29, "temperature_2m"] if (
            "temperature_2m" in self.source
        ) else None
        self.assertAlmostEqual(
            row["temperature_2m_lag_1h"],
            expected,
        )
    def test_rolling_mean_uses_trailing_window(self):
        origin = self.source.loc[30, "time"].tz_convert(
            "Asia/Karachi"
        )
        row = self.row_at(origin)
        expected = self.source.loc[
            28:30, "temperature_2m"
        ].mean()
        self.assertAlmostEqual(
            row["temperature_2m_rolling_mean_3h"],
            expected,
        )
    def test_rolling_std_uses_sample_standard_deviation(self):
        origin = self.source.loc[30, "time"].tz_convert(
            "Asia/Karachi"
        )
        row = self.row_at(origin)
        expected = self.source.loc[
            7:30, "temperature_2m"
        ].std()
        self.assertAlmostEqual(
            row["temperature_2m_rolling_std_24h"],
            expected,
        )
    def test_future_targets_are_correctly_aligned(self):
        origin = self.source.loc[30, "time"].tz_convert(
            "Asia/Karachi"
        )
        row = self.row_at(origin)
        self.assertEqual(
            row["target_temperature_2m_h01"],
            self.source.loc[31, "temperature_2m"],
        )
        self.assertEqual(
            row["target_temperature_2m_h24"],
            self.source.loc[54, "temperature_2m"],
        )
        self.assertEqual(
            row["target_time_h01"],
            origin + pd.Timedelta(hours=1),
        )
        self.assertEqual(
            row["target_time_h24"],
            origin + pd.Timedelta(hours=24),
        )
    def test_future_changes_do_not_change_origin_features(self):
        origin = self.source.loc[30, "time"].tz_convert(
            "Asia/Karachi"
        )
        changed = self.source.copy()
        changed.loc[31:, "temperature_2m"] += 10000
        changed_result = build_forecasting_features(changed)
        original_row = self.row_at(origin)
        changed_row = changed_result.loc[
            changed_result["forecast_origin_time"] == origin
        ].iloc[0]
        self.assertEqual(
            original_row["temperature_2m"],
            changed_row["temperature_2m"],
        )
        self.assertEqual(
            original_row["temperature_2m_lag_1h"],
            changed_row["temperature_2m_lag_1h"],
        )
        self.assertEqual(
            original_row["temperature_2m_rolling_mean_24h"],
            changed_row["temperature_2m_rolling_mean_24h"],
        )
    def test_input_dataframe_is_not_modified(self):
        original = self.source.copy(deep=True)
        build_forecasting_features(self.source)
        pd.testing.assert_frame_equal(self.source, original)
    def test_duplicate_timestamps_are_rejected(self):
        invalid = self.source.copy()
        invalid.loc[1, "time"] = invalid.loc[0, "time"]
        with self.assertRaises(ValueError):
            build_forecasting_features(invalid)
    def test_missing_required_column_is_rejected(self):
        invalid = self.source.drop(columns=["temperature_2m"])
        with self.assertRaises(ValueError):
            build_forecasting_features(invalid)
if __name__ == "__main__":
    unittest.main()
