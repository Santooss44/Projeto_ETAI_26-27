"""
History of a customer at the moment of a new purchase, built from the customer's earlier purchases
in the training data. Used by the client interface (client.py): the columns follow the same
definitions as the data files (checked against the training rows in notebook 05).
"""
import numpy as np
import pandas as pd

WINDOWS = [30, 90, 180, 365]


def customer_history(purchases, customer_id, date, config):
    """
    History columns for a purchase of `customer_id` on `date`, from that customer's purchases in
    `purchases` dated before it. A new customer gets the values of a first purchase: no purchases,
    tenure 0, and the averages and gaps missing.
    """
    columns = config["columns"]
    date = pd.Timestamp(date)
    earlier = purchases[(purchases[columns["customer_id"]] == customer_id) & (purchases[columns["date"]] < date)]
    values, dates = earlier["Total a Pagar"], earlier[columns["date"]].sort_values()
    gaps = dates.diff().dt.days.dropna()
    n = len(earlier)

    history = {
        "prior_purchase_count": n,
        "prior_total_spend": values.sum(),
        "prior_mean_purchase_value": values.mean() if n > 0 else np.nan,
        "prior_std_purchase_value": values.std() if n > 1 else np.nan,
        "prior_min_purchase_value": values.min() if n > 0 else np.nan,
        "prior_max_purchase_value": values.max() if n > 0 else np.nan,
        "days_since_previous_purchase": (date - dates.max()).days if n > 0 else np.nan,
        "customer_tenure_days": (date - dates.min()).days if n > 0 else 0,
        "prior_mean_gap_days": gaps.mean() if n > 1 else np.nan,
        "prior_std_gap_days": gaps.std() if n > 2 else np.nan,
    }
    for days in WINDOWS:
        in_window = earlier[columns["date"]] >= date - pd.Timedelta(days=days)
        history[f"purchase_count_{days}d"] = int(in_window.sum())
        history[f"spend_{days}d"] = values[in_window].sum()
    return history
