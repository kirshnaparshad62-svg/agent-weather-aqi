import unittest
import pandas as pd
from src.forecasting.live_features import validate_source
class TestValidateSource(unittest.TestCase):
    def setUp(self):
        self.valid_data = pd.DataFrame({
            "time": [
                "2026-12-22T00:00:00Z",
                "2026-12-22T01:00:00Z",
                "2026-12-22T02:00:00Z",
            ],
            "time_relation": ["past", " CURRENT ", "forecast"],
            "latitude": [25.4, 25.4, 25.4],
            "longitude": [68.4, 68.4, 68.4],
            "timezone": ["Asia/Karachi"] * 3,
        })
    def test_valid_input_is_normalized(self):
        result = validate_source(self.valid_data, "Test source")
        self.assertEqual(len(result), 3)
        self.assertEqual(result["time_relation"].tolist(),
                         ["past", "current", "forecast"])
        self.assertEqual(str(result["time"].dt.tz),
                         "Asia/Karachi")
    def test_original_dataframe_is_not_modified(self):
        original = self.valid_data.copy(deep=True)
        validate_source(self.valid_data, "Test source")
        pd.testing.assert_frame_equal(self.valid_data, original)
    def test_missing_required_column(self):
        data = self.valid_data.drop(columns=["latitude"])
        with self.assertRaisesRegex(ValueError, "missing columns"):
            validate_source(data, "Test source")
    def test_duplicate_timestamps(self):
        data = self.valid_data.copy()
        data.loc[1, "time"] = data.loc[0, "time"]
        with self.assertRaisesRegex(ValueError, "duplicate timestamps"):
            validate_source(data, "Test source")
    def test_unexpected_time_relation(self):
        data = self.valid_data.copy()
        data.loc[0, "time_relation"] = "unknown"
        with self.assertRaisesRegex(ValueError, "unexpected"):
            validate_source(data, "Test source")
    def test_no_current_row(self):
        data = self.valid_data.copy()
        data.loc[1, "time_relation"] = "past"
        with self.assertRaisesRegex(ValueError, "exactly one current row"):
            validate_source(data, "Test source")
    def test_multiple_current_rows(self):
        data = self.valid_data.copy()
        data.loc[2, "time_relation"] = "current"
        with self.assertRaisesRegex(ValueError, "exactly one current row"):
            validate_source(data, "Test source")
    def test_invalid_timestamp(self):
        data = self.valid_data.copy()
        data.loc[0, "time"] = "not-a-timestamp"
        with self.assertRaises((ValueError, TypeError)):
            validate_source(data, "Test source")
if __name__ == "__main__":
    unittest.main()
