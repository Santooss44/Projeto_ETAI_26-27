import unittest

import numpy as np
import pandas as pd

from src.preprocessing import clean_dataset, split_features_target


class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame({
            "ID": [1, 2, 3],
            "customer_id": [7, 7, 8],
            "purchase_date": ["2024-01-01", "2024-02-01", "2024-03-01"],
            "prior_purchase_count": [2, 0, 3],
            "prior_total_spend": [100.0, 0.0, 150.0],
            "prior_mean_purchase_value": [-50.0, np.nan, np.nan],
            "prior_min_purchase_value": [40.0, np.nan, 40.0],
            "prior_max_purchase_value": [60.0, np.nan, 60.0],
            "spend_180d": [50.0, 0.0, 30.0],
            "spend_365d": [1e9, 0.0, 25.0],
            "repeat_purchase_90d": [1, 0, 1],
            "spend_next_90d": [100.0, np.nan, 200.0],
        })
        self.config = {
            "column_bound_tolerance": 0.01,
            "validity_rules": {
                "spend_365d": {"min": 0, "max": "prior_total_spend",
                              "min_column": "spend_180d", "invalid_values": [1e9]},
            },
            "historical_mean": {
                "enabled": True, "bound_tolerance": 0.01,
                "relative_tolerance": 0.001, "absolute_tolerance": 1e-8,
                "invalid_values": [1e9],
            },
        }

    def test_cleaning_and_row_independence(self):
        before = self.raw.copy(deep=True)
        cleaned = clean_dataset(self.raw, self.config)
        pd.testing.assert_frame_equal(self.raw, before)
        pd.testing.assert_series_equal(cleaned["ID"], before["ID"])
        self.assertEqual(cleaned.loc[0, "prior_mean_purchase_value"], 50.0)
        self.assertTrue(pd.isna(cleaned.loc[1, "prior_mean_purchase_value"]))
        self.assertEqual(cleaned.loc[2, "prior_mean_purchase_value"], 50.0)
        self.assertTrue(pd.isna(cleaned.loc[0, "spend_365d"]))
        self.assertTrue(pd.isna(cleaned.loc[2, "spend_365d"]))
        pd.testing.assert_frame_equal(cleaned, clean_dataset(cleaned, self.config))
        for idx in before.index:
            pd.testing.assert_frame_equal(cleaned.loc[[idx]], clean_dataset(before.loc[[idx]], self.config))

    def test_no_target_leakage(self):
        for target in ["repeat_purchase_90d", "spend_next_90d"]:
            X, y, extras = split_features_target(
                self.raw, {"target": target, "extras_columns": ["ID", "customer_id", "purchase_date"]},
                ["prior_mean_purchase_value"])
            self.assertFalse({"repeat_purchase_90d", "spend_next_90d", "ID",
                              "customer_id", "purchase_date"}.intersection(X.columns))
            pd.testing.assert_series_equal(y, self.raw[target])
            self.assertIn("prior_mean_purchase_value_was_missing", X.columns)


if __name__ == "__main__":
    unittest.main()
