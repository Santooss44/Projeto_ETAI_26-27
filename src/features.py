"""
Feature engineering. Every new feature uses only the purchase itself and the customer table, so
it is added inside the model pipeline and works the same way for the training data, the test and
a new purchase.
"""
import numpy as np
import pandas as pd


def add_features(df, customers, config):
    """
    Adds the date parts, ratios of the current purchase, history rates and trends, and the
    customer table columns.
    """
    columns = config["columns"]
    df = df.copy()

    # Parts of the purchase date (decision 3: the raw date is not a feature)
    dates = pd.to_datetime(df[columns["date"]])
    df["purchase_year"] = dates.dt.year
    df["purchase_month"] = dates.dt.month
    df["purchase_weekday"] = dates.dt.day_of_week

    # Current purchase compared with itself and with the customer's own history
    df["discount_rate"] = (df["Total Desc_ Linha"] + df["Total Desc_ Global"]) / df["Total Bruto"]
    df["margin_rate"] = (df["Total Liquido"] - df["Custo"]) / df["Total Liquido"]
    df["value_vs_customer_mean"] = df["Total a Pagar"] / df["prior_mean_purchase_value"]
    df["gap_vs_customer_mean"] = df["days_since_previous_purchase"] / df["prior_mean_gap_days"]

    # History totals grow with time since the data starts in 2015; per year of tenure they do not.
    # A first purchase (no history, tenure 0) gets 0.
    years = df["customer_tenure_days"] / 365
    has_history = df["customer_tenure_days"] > 0
    df["purchases_per_year"] = np.where(has_history, df["prior_purchase_count"] / years, 0)
    df["spend_per_year"] = np.where(has_history, df["prior_total_spend"] / years, 0)

    # Trend: purchases and spend in the last 90 days against a quarter of the last 365 days
    # (above 1: buying more than in the last year; below 1: slowing down). No purchase in a year gets 0.
    df["purchase_trend"] = np.where(df["purchase_count_365d"] > 0,
                                    df["purchase_count_90d"] / (df["purchase_count_365d"] / 4), 0)
    df["spend_trend"] = df["spend_90d"] / (df["spend_365d"] / 4)

    # Customer table (decision 14), matched through customer_id
    info = customers.set_index(columns["customer_id"])
    for col in config["customers"]["kept_columns"]:
        df[col] = df[columns["customer_id"]].map(info[col])
    df["years_as_customer"] = df["purchase_year"] - df["customer_since_year"]

    # Divisions by zero become missing values, imputed later in the pipeline
    return df.replace([np.inf, -np.inf], np.nan)


def model_feature_columns(numeric, categorical, config):
    """Feature lists of the model (decision 17): base columns minus the replaced ones, plus the new ones."""
    features = config["features"]
    numeric = [col for col in numeric if col not in features["replaced"]] + features["added_numeric"]
    categorical = categorical + features["added_categorical"]
    return numeric, categorical
