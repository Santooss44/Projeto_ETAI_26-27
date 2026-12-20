import unittest

import pandas as pd

from src.evaluate import date_splits, TimeOrderedSplit, split_dev_test_by_date, restrict_splits


class TemporalValidationTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.Series(pd.date_range("2020-01-01", periods=30, freq="30D"),
                               index=range(100, 130))
        self.X = pd.DataFrame({"value": range(30)}, index=self.dates.index)
        self.y = pd.Series([0, 1] * 15, index=self.dates.index)
        self.extras = pd.DataFrame({"purchase_date": self.dates})

    def test_gap_and_holdout(self):
        splits = list(date_splits(self.dates, 4, 90))
        for tr, va in splits:
            self.assertGreater((self.dates.iloc[va].min() - self.dates.iloc[tr].max()).days, 90)
            self.assertFalse(set(tr) & set(va))
        dev, locked, yd, yl, ed, el = split_dev_test_by_date(
            self.X, self.y, self.extras, "purchase_date", 4, 90)
        self.assertTrue(dev.index.equals(yd.index) and dev.index.equals(ed.index))
        self.assertTrue(locked.index.equals(yl.index) and locked.index.equals(el.index))
        self.assertEqual(list(locked.index), list(self.X.index[splits[-1][1]]))

    def test_subset_preserves_reference_membership(self):
        cv = TimeOrderedSplit(self.dates, 3, 90)
        splits = list(cv.split(self.X))
        subset = self.X.iloc[1::2]
        restricted = list(restrict_splits(subset, self.X, splits))
        for (tr, va), (rt, rv) in zip(splits, restricted):
            self.assertEqual(set(subset.index[rt]), set(self.X.index[tr]) & set(subset.index))
            self.assertEqual(set(subset.index[rv]), set(self.X.index[va]) & set(subset.index))

    def test_invalid_folds(self):
        with self.assertRaises(ValueError):
            list(date_splits([pd.NaT, "2024-01-01"], 1))
        with self.assertRaises(ValueError):
            list(date_splits(self.dates, 4, 10000))


if __name__ == "__main__":
    unittest.main()
