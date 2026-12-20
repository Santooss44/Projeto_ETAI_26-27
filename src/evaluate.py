"""Time-ordered model assessment, adapted from the course date splitter."""
import numpy as np
import pandas as pd


def date_splits(dates, n_splits=5, gap_days=0):
    """Yield positional train/validation indices, with an expanding training window."""
    dates = pd.to_datetime(pd.Series(dates), errors="raise").reset_index(drop=True)
    if dates.isna().any():
        raise ValueError("Temporal validation requires valid purchase dates")
    if n_splits < 1 or gap_days < 0:
        raise ValueError("n_splits must be positive and gap_days non-negative")
    unique_dates = np.sort(dates.unique())
    if len(unique_dates) < n_splits + 1:
        raise ValueError("Not enough distinct dates for the requested folds")
    edges = np.array_split(unique_dates, n_splits + 1)
    for block in edges[1:]:
        start, end = block[0], block[-1]
        train = np.where(dates < start - pd.Timedelta(days=gap_days))[0]
        val = np.where((dates >= start) & (dates <= end))[0]
        if not len(train) or not len(val):
            raise ValueError("Empty temporal fold; review n_splits and the safety gap")
        yield train, val


class TimeOrderedSplit:
    """Scikit-learn-compatible splitter using dates indexed by original row labels."""

    def __init__(self, dates: pd.Series, n_splits: int = 5, gap_days: int = 0):
        self.dates = pd.to_datetime(dates, errors="raise")
        if not self.dates.index.is_unique:
            raise ValueError("Date index must be unique")
        self.n_splits = n_splits
        self.gap_days = gap_days

    def split(self, X, y=None, groups=None):
        if not X.index.is_unique:
            raise ValueError("X must have a unique index")
        return date_splits(self.dates.loc[X.index], self.n_splits, self.gap_days)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


def split_dev_test_by_date(X, y, extras, date_column, n_splits, gap_days):
    """Reserve the last chronological block; omit rows in the safety gap."""
    if not X.index.is_unique or not X.index.equals(y.index) or not X.index.equals(extras.index):
        raise ValueError("X, y and extras must have identical, unique row indices")
    dev_idx, test_idx = list(date_splits(extras[date_column], n_splits, gap_days))[-1]
    return (X.iloc[dev_idx], X.iloc[test_idx], y.iloc[dev_idx], y.iloc[test_idx],
            extras.iloc[dev_idx], extras.iloc[test_idx])


def restrict_splits(X_subset, X_reference, splits):
    """Reuse the same temporal boundaries on an eligible subset (e.g. regression).

    The reference folds contain positional indices in X_reference. The returned
    indices are positions in X_subset, preserving its original row order.
    """
    if not X_reference.index.is_unique or not X_subset.index.is_unique:
        raise ValueError("Row indices must be unique")
    if not X_subset.index.isin(X_reference.index).all():
        raise ValueError("Subset contains rows outside the reference dataset")
    for train_idx, val_idx in splits:
        train = np.flatnonzero(X_subset.index.isin(X_reference.index[train_idx]))
        val = np.flatnonzero(X_subset.index.isin(X_reference.index[val_idx]))
        if not len(train) or not len(val):
            raise ValueError("Empty subset fold; review the validation strategy")
        yield train, val
