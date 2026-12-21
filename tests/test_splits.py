import unittest

import numpy as np
import pandas as pd

from src.splits import DateSplits


class DateSplitsTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.Series(pd.date_range("2020-01-01", periods=60, freq="15D"), index=range(100, 160))
        self.X = pd.DataFrame({"value": range(60)}, index=self.dates.index)

    def test_gap_and_order(self):
        splits = list(DateSplits(self.dates, n_splits=4, gap_days=90).split(self.X))
        self.assertEqual(len(splits), 4)
        for train_idx, val_idx in splits:
            self.assertFalse(set(train_idx) & set(val_idx))
            gap = (self.dates.iloc[val_idx].min() - self.dates.iloc[train_idx].max()).days
            self.assertGreaterEqual(gap, 90)

    def test_validation_blocks_follow_each_other(self):
        splits = list(DateSplits(self.dates, n_splits=4, gap_days=90).split(self.X))
        for (_, first), (_, second) in zip(splits, splits[1:]):
            self.assertLess(self.dates.iloc[first].max(), self.dates.iloc[second].min())

    def test_train_start(self):
        start = "2021-01-01"
        for train_idx, _ in DateSplits(self.dates, n_splits=4, gap_days=90, train_start=start).split(self.X):
            self.assertTrue((self.dates.iloc[train_idx] >= pd.Timestamp(start)).all())

    def test_rows_matched_by_index(self):
        # A subset of the rows keeps each row's own date
        subset = self.X.iloc[::2]
        for train_idx, val_idx in DateSplits(self.dates, n_splits=3, gap_days=90).split(subset):
            self.assertTrue(np.all(self.dates.loc[subset.index[train_idx]].values
                                   < self.dates.loc[subset.index[val_idx]].min()))


if __name__ == "__main__":
    unittest.main()
