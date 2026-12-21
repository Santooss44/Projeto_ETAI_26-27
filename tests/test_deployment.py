import unittest

import numpy as np
import pandas as pd

from predict import predict
from src.data import load_config
from src.features import add_features, model_feature_columns
from src.history import customer_history
from src.preprocessing import split_feature_columns
from test_cleaning import purchases as example_purchases


class FixedClassifier:
    """Stand-in for the saved classifier: the probability of a return is given per row."""

    def __init__(self, probabilities):
        self.probabilities = np.asarray(probabilities)

    def predict_proba(self, X):
        return np.column_stack([1 - self.probabilities[:len(X)], self.probabilities[:len(X)]])


class FixedRegressor:
    """Stand-in for the saved spend model: a negative spend for the first row, 500 for the others."""

    def predict(self, X):
        return np.r_[-10.0, np.full(len(X) - 1, 500.0)]


class DeploymentTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.earlier = pd.DataFrame({
            "customer_id": [7, 7, 7, 8],
            "purchase_date": pd.to_datetime(["2023-01-01", "2023-11-01", "2023-12-01", "2023-12-15"]),
            "Total a Pagar": [100.0, 40.0, 60.0, 10.0],
        })

    def test_history_of_a_returning_customer(self):
        history = customer_history(self.earlier, 7, "2024-01-01", self.config)
        self.assertEqual(history["prior_purchase_count"], 3)
        self.assertEqual(history["prior_total_spend"], 200.0)
        self.assertEqual(history["days_since_previous_purchase"], 31)
        self.assertEqual(history["customer_tenure_days"], 365)
        self.assertEqual(history["purchase_count_90d"], 2)
        self.assertEqual(history["spend_90d"], 100.0)
        self.assertEqual(history["purchase_count_365d"], 3)

    def test_history_of_a_new_customer(self):
        history = customer_history(self.earlier, 99, "2024-01-01", self.config)
        self.assertEqual(history["prior_purchase_count"], 0)
        self.assertEqual(history["customer_tenure_days"], 0)
        self.assertTrue(np.isnan(history["prior_mean_purchase_value"]))

    def test_spend_only_for_predicted_returns(self):
        purchases = example_purchases().drop(columns=["repeat_purchase_90d", "spend_next_90d"])
        result = predict(purchases, FixedClassifier([0.9, 0.1, 0.5]), FixedRegressor(), self.config)
        self.assertEqual(len(result), len(purchases))
        self.assertEqual(result["repeat_purchase_90d"].tolist(), [1, 0, 1])
        self.assertTrue(pd.isna(result.loc[1, "spend_next_90d"]))
        self.assertEqual(result["spend_next_90d"].tolist()[::2], [0.0, 500.0])    # never negative

    def test_features_use_only_the_row_and_customer_table(self):
        customers = pd.DataFrame({"customer_id": [7, 8], "customer_since_year": [2019, 2022],
                                  "country_or_region": ["A", "B"], "commercial_region": ["R1", "R2"]})
        rows = pd.DataFrame({
            "customer_id": [7, 8], "purchase_date": ["2024-01-01", "2024-06-01"],
            "Total a Pagar": [120.0, 50.0], "Total Bruto": [100.0, 0.0], "Total Liquido": [100.0, 40.0],
            "Total Desc_ Linha": [10.0, 0.0], "Total Desc_ Global": [0.0, 0.0], "Custo": [60.0, 30.0],
            "prior_mean_purchase_value": [100.0, np.nan], "days_since_previous_purchase": [30.0, np.nan],
            "prior_mean_gap_days": [15.0, np.nan], "customer_tenure_days": [365, 0],
            "prior_purchase_count": [10, 0], "prior_total_spend": [1000.0, 0.0],
            "purchase_count_90d": [2, 0], "purchase_count_365d": [8, 0], "spend_90d": [200.0, 0.0],
            "spend_365d": [800.0, 0.0],
        })
        together = add_features(rows, customers, self.config)
        for i in rows.index:
            pd.testing.assert_frame_equal(together.loc[[i]], add_features(rows.loc[[i]], customers, self.config))
        self.assertEqual(together.loc[0, "purchases_per_year"], 10.0)
        self.assertEqual(together.loc[1, "purchases_per_year"], 0.0)       # first purchase
        self.assertTrue(np.isnan(together.loc[1, "discount_rate"]))       # division by zero becomes missing
        self.assertEqual(together.loc[0, "years_as_customer"], 5)

    def test_targets_and_identifiers_are_never_features(self):
        purchases = example_purchases().assign(spend_recovered=False, document_series="2",
                                               commercial_zone="Zone 4", payment_type="3")
        numeric, categorical = model_feature_columns(*split_feature_columns(purchases, self.config), self.config)
        not_features = {"repeat_purchase_90d", "spend_next_90d", "ID", "customer_id", "purchase_date",
                        "spend_recovered", "document_series", "commercial_zone"}
        self.assertFalse(not_features & set(numeric + categorical))
        self.assertIn("payment_type", categorical)


if __name__ == "__main__":
    unittest.main()
