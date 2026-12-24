import unittest
import pandas as pd
from src.preprocessing.temporal_data_split import (
    create_splits,
    identify_columns,
    validate_target_boundaries,
)
def make_dataset(rows=200):
    times = pd.date_range(
        "2026-01-01",
        periods=rows,
        freq="h",
        tz="UTC",
    )
    return pd.DataFrame({
        "forecast_origin_time": times,
        "temperature_2m": range(rows),
        "target_temperature_2m_h01": range(rows),
        "target_time_h01": times + pd.Timedelta(hours=1),
    })
class TestTemporalDataSplit(unittest.TestCase):
    def setUp(self):
        self.df = make_dataset()
        self.predictors, self.targets = identify_columns(self.df)
    def test_identifies_predictors_and_targets(self):
        self.assertIn("temperature_2m", self.predictors)
        self.assertIn("target_temperature_2m_h01", self.targets)
        self.assertIn("target_time_h01", self.targets)
        self.assertNotIn("forecast_origin_time", self.predictors)
    def test_split_sizes(self):
        train, validation, test = create_splits(
            self.df, self.predictors, self.targets
        )
        self.assertEqual(len(train), 116)
        self.assertEqual(len(validation), 6)
        self.assertEqual(len(test), 30)
    def test_partitions_are_chronological(self):
        train, validation, test = create_splits(
            self.df, self.predictors, self.targets
        )
        self.assertLess(
            train["forecast_origin_time"].max(),
            validation["forecast_origin_time"].min(),
        )
        self.assertLess(
            validation["forecast_origin_time"].max(),
            test["forecast_origin_time"].min(),
        )
    def test_target_windows_do_not_overlap(self):
        train, validation, test = create_splits(
            self.df, self.predictors, self.targets
        )
        validate_target_boundaries(train, validation, test)
    def test_training_overlap_is_rejected(self):
        train, validation, test = create_splits(
            self.df, self.predictors, self.targets
        )
        validation = validation.copy()
        validation.loc[
            validation.index[0], "forecast_origin_time"
        ] = (
            train["forecast_origin_time"].max()
            + pd.Timedelta(hours=24)
        )
        with self.assertRaises(ValueError):
            validate_target_boundaries(train, validation, test)
    def test_empty_partition_is_rejected(self):
        train, validation, test = create_splits(
            self.df, self.predictors, self.targets
        )
        with self.assertRaises(ValueError):
            validate_target_boundaries(
                train, validation.iloc[0:0], test
            )
if __name__ == "__main__":
    unittest.main()
