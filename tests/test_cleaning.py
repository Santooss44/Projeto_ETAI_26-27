import unittest

import numpy as np
import pandas as pd

from src.cleaning import clean_purchases, drop_empty_rows, recover_spend
from src.data import load_config


def purchases():
    """Three purchases: one with impossible values, one first purchase, one valid."""
    return pd.DataFrame({
        "ID": [1, 2, 3],
        "customer_id": [7, 8, 9],
        "purchase_date": ["2024-01-01", "2024-02-01", "2024-03-01"],
        "Total a Pagar": [100.0, 50.0, 80.0],
        "days_since_previous_purchase": [-4.0, np.nan, 10.0],
        "prior_purchase_count": [2, 0, 3],
        "prior_total_spend": [100.0, 0.0, 150.0],
        "prior_mean_purchase_value": [-50.0, np.nan, 1e9],
        "prior_min_purchase_value": [40.0, np.nan, 40.0],
        "prior_max_purchase_value": [60.0, np.nan, 500.0],
        "purchase_count_180d": [1, 0, 1],
        "purchase_count_365d": [2, 0, 1],
        "spend_180d": [50.0, 0.0, 30.0],
        "spend_365d": [1e9, 0.0, 25.0],
        "random_noise": [0.1, 0.2, 0.3],
        "repeat_purchase_90d": [1, 0, 1],
        "spend_next_90d": [100.0, np.nan, 200.0],
    })


class CleaningTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.raw = purchases()

    def test_impossible_values_become_missing(self):
        cleaned = clean_purchases(self.raw, self.config)
        self.assertTrue(pd.isna(cleaned.loc[0, "days_since_previous_purchase"]))  # code -4
        self.assertTrue(pd.isna(cleaned.loc[0, "spend_365d"]))                    # code 1e9
        self.assertTrue(pd.isna(cleaned.loc[2, "prior_max_purchase_value"]))      # above total minus the others
        self.assertEqual(cleaned.loc[2, "days_since_previous_purchase"], 10.0)

    def test_mean_is_total_divided_by_count(self):
        cleaned = clean_purchases(self.raw, self.config)
        self.assertEqual(cleaned.loc[0, "prior_mean_purchase_value"], 50.0)
        self.assertEqual(cleaned.loc[2, "prior_mean_purchase_value"], 50.0)
        self.assertTrue(pd.isna(cleaned.loc[1, "prior_mean_purchase_value"]))     # first purchase

    def test_input_unchanged_and_rows_independent(self):
        before = self.raw.copy(deep=True)
        cleaned = clean_purchases(self.raw, self.config)
        pd.testing.assert_frame_equal(self.raw, before)
        self.assertEqual(len(cleaned), len(self.raw))
        for i in self.raw.index:
            pd.testing.assert_frame_equal(cleaned.loc[[i]], clean_purchases(self.raw.loc[[i]], self.config))

    def test_cleaning_twice_changes_nothing(self):
        cleaned = clean_purchases(self.raw, self.config)
        pd.testing.assert_frame_equal(cleaned, clean_purchases(cleaned, self.config))

    def test_empty_rows_dropped_from_training_only(self):
        empty = pd.DataFrame({col: [np.nan] for col in self.raw.columns})
        empty[["ID", "customer_id", "repeat_purchase_90d"]] = [4, 7, 1]
        train = pd.concat([self.raw, empty], ignore_index=True)
        self.assertEqual(len(drop_empty_rows(train, self.config)), len(self.raw))

    def test_spend_recovered_from_next_90_days(self):
        train = pd.DataFrame({
            "customer_id": [7, 7, 7, 8],
            "purchase_date": pd.to_datetime(["2024-01-01", "2024-01-20", "2024-02-10", "2024-12-31"]),
            "Total a Pagar": [100.0, 30.0, 20.0, 5.0],
            "repeat_purchase_90d": [1, 1, 0, 0],
            "spend_next_90d": [np.nan, 20.0, np.nan, np.nan],
        })
        recovered = recover_spend(train, [], self.config)
        self.assertEqual(recovered.loc[0, "spend_next_90d"], 50.0)   # 30 + 20 in the next 90 days
        self.assertTrue(recovered.loc[0, "spend_recovered"])
        self.assertFalse(recovered.loc[2, "spend_recovered"])         # no return: target not applicable


if __name__ == "__main__":
    unittest.main()
