"""
Data cleaning shared by the training data, the test data and each new purchase.
Each step follows a decision in DECISIONS.md.
"""
import numpy as np
import pandas as pd


def numeric_feature_columns(df, config):
    """Numeric columns checked for impossible values (identifiers, targets and noise excluded)."""
    columns = config["columns"]
    skip = [columns["id"], columns["customer_id"], columns["classification_target"],
            columns["regression_target"], columns["noise"]]
    return [col for col in df.select_dtypes("number").columns if col not in skip]


def drop_empty_rows(df, config):
    """Remove the rows with no feature information (decision 4). Training data only."""
    columns = config["columns"]
    not_features = [columns["id"], columns["customer_id"],
                    columns["classification_target"], columns["regression_target"]]
    features = [col for col in df.columns if col not in not_features]
    return df[~df[features].isna().all(axis=1)].copy()


def find_contradictions(df):
    """Values that contradict other variables of the same purchase (decision 8)."""
    mean_value = df["prior_mean_purchase_value"]
    max_value = df["prior_max_purchase_value"]
    min_value = df["prior_min_purchase_value"]
    total, count = df["prior_total_spend"], df["prior_purchase_count"]
    older_purchases = df["purchase_count_365d"] - df["purchase_count_180d"]

    return {
        # The average cannot exceed the largest purchase
        "prior_mean_purchase_value": mean_value > max_value + 0.01,
        # The largest purchase cannot exceed the total minus the other purchases (each at least the minimum)
        "prior_max_purchase_value": max_value > total - (count - 1) * min_value + 0.01,
        # The 365-day spend cannot exceed the total, nor the 180-day spend plus the older purchases
        # valued at most at the largest purchase
        "spend_365d": (df["spend_365d"] > total + 0.01)
                      | (df["spend_365d"] > df["spend_180d"] + older_purchases * max_value + 0.01),
    }


def clean_purchases(df, config):
    """Cleaning applied in the same way to the training data, the test data and each new purchase."""
    df = df.copy()

    # Decision 3: the purchase date is a date
    date = config["columns"]["date"]
    df[date] = pd.to_datetime(df[date])

    # Decision 8: negative values and the codes 1e9 and -4 become missing
    numeric = numeric_feature_columns(df, config)
    placeholder = config["cleaning"]["placeholder_value"]
    df[numeric] = df[numeric].where((df[numeric] >= 0) & (df[numeric] < placeholder))

    # Decision 8: values that contradict other variables of the same purchase become missing
    for col, mask in find_contradictions(df).items():
        df.loc[mask, col] = np.nan

    # Decision 9: the average purchase value is the total spend divided by the number of purchases
    has_history = df["prior_purchase_count"] > 0
    df.loc[has_history, "prior_mean_purchase_value"] = df["prior_total_spend"] / df["prior_purchase_count"]
    return df


def recover_spend(df, lost_purchase_customers, config):
    """
    Decision 11: when the customer returned but the spend is missing, the spend is the sum of the
    amounts paid in the customer's purchases of the next 90 days, if those days are in the data and
    the customer has no lost purchases. Training data only. The recovered rows are marked.
    """
    columns = config["columns"]
    customer, date, spend = columns["customer_id"], columns["date"], columns["regression_target"]
    horizon = pd.Timedelta(days=config["validation"]["horizon_days"])
    df = df.copy()

    complete_window = df[date] <= df[date].max() - horizon
    to_recover = ((df[columns["classification_target"]] == 1) & df[spend].isna() & complete_window
                  & ~df[customer].isin(lost_purchase_customers))

    def spend_in_next_days(row):
        same_customer = df[customer] == row[customer]
        in_window = (df[date] > row[date]) & (df[date] <= row[date] + horizon)
        return df.loc[same_customer & in_window, "Total a Pagar"].sum()

    df[config["cleaning"]["recovered_flag"]] = to_recover
    df.loc[to_recover, spend] = df[to_recover].apply(spend_in_next_days, axis=1)
    return df


def prepare_training_data(train, config):
    """Cleaning of the training data: decisions 4, 3, 8, 9 and 11, in this order."""
    customer = config["columns"]["customer_id"]
    clean = drop_empty_rows(train, config)
    # Customers with empty rows have purchases whose data was lost (notebook 01, section 4.2)
    lost_purchase_customers = train.loc[~train.index.isin(clean.index), customer].unique()
    clean = clean_purchases(clean, config)
    return recover_spend(clean, lost_purchase_customers, config)


def add_customer_info(df, customers, config):
    """Add the customer variables kept for feature engineering (decision 14)."""
    customer = config["columns"]["customer_id"]
    kept = customers.set_index(customer)[config["customers"]["kept_columns"]]
    return df.join(kept, on=customer)
