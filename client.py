"""
Client interface: for one new purchase, the probability and decision of a repeat purchase in the
next 90 days and the expected spend. Uses the models saved by main.py. Run from the project folder:

    python client.py examples/returning_customer.json   # purchase described in a JSON file
    python client.py                                    # asks for the purchase in the terminal

The purchase has only its own data (customer, date, amounts, payment, transport...). The customer's
history at that date is built from the customer's earlier purchases in the training data; a
customer with no earlier purchases is treated as a new customer.
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from predict import predict
from src.cleaning import clean_purchases, drop_empty_rows
from src.data import ROOT, load_config, load_data
from src.history import customer_history

# Data of the purchase itself, asked in the terminal (Enter leaves a value unknown)
PURCHASE_FIELDS = ["customer_id", "purchase_date", "Total a Pagar", "Total Bruto", "Total Liquido", "Total Imp_",
                   "Total Portes", "Total Desc_ Global", "Total Desc_ Linha", "Custo", "N_ Detalhes",
                   "invoice_count_current_purchase", "payment_type", "salesperson", "transport_method", "warehouse"]
TEXT_FIELDS = ["purchase_date", "payment_type", "salesperson", "transport_method", "warehouse"]


def ask_purchase():
    """Asks for each field of the purchase; numbers are converted, empty answers become unknown."""
    purchase = {}
    for field in PURCHASE_FIELDS:
        answer = input(f"{field}: ").strip()
        if answer:
            purchase[field] = answer if field in TEXT_FIELDS else float(answer.replace(",", "."))
    return purchase


def purchase_row(purchase, history, config):
    """One-row table with the columns of test.csv: the purchase, its history, and a placeholder ID."""
    columns = config["columns"]
    row = {**purchase, **history, columns["id"]: purchase.get(columns["id"], 0), columns["noise"]: np.nan}
    return pd.DataFrame([row])


def main():
    config = load_config()
    columns = config["columns"]
    parser = argparse.ArgumentParser(description="Prediction for one new purchase.")
    parser.add_argument("purchase", nargs="?", help="JSON file with the purchase (without it, the terminal asks)")
    args = parser.parse_args()

    if args.purchase:
        with open(args.purchase, encoding="utf-8") as file:
            purchase = json.load(file)
    else:
        purchase = ask_purchase()
    purchase[columns["customer_id"]] = int(purchase[columns["customer_id"]])

    # The customer's earlier purchases, from the cleaned training data
    train_raw, _, _ = load_data(config)
    known_purchases = clean_purchases(drop_empty_rows(train_raw, config), config)
    history = customer_history(known_purchases, purchase[columns["customer_id"]], purchase[columns["date"]], config)

    models_dir = ROOT / config["paths"]["models"]
    classifier = joblib.load(models_dir / "classifier.joblib")
    regressor = joblib.load(models_dir / "regressor.joblib")
    result = predict(purchase_row(purchase, history, config), classifier, regressor, config).iloc[0]

    count = history["prior_purchase_count"]
    if count == 0:
        print(f"\nCliente {purchase[columns['customer_id']]}: cliente novo (sem compras anteriores)")
    else:
        print(f"\nCliente {purchase[columns['customer_id']]}: cliente com {count} compras anteriores, "
              f"a última há {history['days_since_previous_purchase']:.0f} dias")
    threshold = config["final"]["classification"]["threshold"]
    decision = "volta a comprar" if result[columns["classification_target"]] == 1 else "não volta a comprar"
    print(f"Probabilidade de voltar a comprar nos próximos 90 dias: {result['probability']:.2f} "
          f"(limiar {threshold}) -> {decision}")
    if result[columns["classification_target"]] == 1:
        amount = f"{result[columns['regression_target']]:,.0f}".replace(",", " ")
        print(f"Gasto previsto nos próximos 90 dias: {amount} €")
    else:
        print("Gasto previsto nos próximos 90 dias: 0 € (o modelo prevê que não volta)")


if __name__ == "__main__":
    main()
