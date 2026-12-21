"""
Temporal validation: train on the past, validate on the block after it, and leave a gap as long
as the target's horizon, so that no training target is built from days in the validation block.
"""
import numpy as np
import pandas as pd


class DateSplits:
    """
    Time-ordered cross-validation on dates, usable wherever scikit-learn expects a `cv`.

    The sorted unique dates are cut into `n_splits + 1` consecutive blocks. Fold i validates on
    block i + 1 and trains on every row dated before (start of that block - `gap_days`). Each row
    is matched to its date through the index of `X`. With `train_start`, training rows dated
    before it are left out; the validation blocks stay the same.
    """

    def __init__(self, dates, n_splits=4, gap_days=90, train_start=None):
        self.dates = pd.to_datetime(dates)
        self.n_splits = n_splits
        self.gap_days = gap_days
        self.train_start = train_start

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        dates = self.dates.loc[X.index].to_numpy()
        blocks = np.array_split(np.unique(dates), self.n_splits + 1)
        gap = np.timedelta64(self.gap_days, "D")
        for block in blocks[1:]:
            start, end = block[0], block[-1]
            train_rows = dates < start - gap
            if self.train_start is not None:
                train_rows &= dates >= np.datetime64(self.train_start)
            train_idx = np.where(train_rows)[0]
            val_idx = np.where((dates >= start) & (dates <= end))[0]
            yield train_idx, val_idx
