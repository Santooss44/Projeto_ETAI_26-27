"""
Batch prediction with the models saved by main.py (no training). Run from the project folder:

    python predict.py                  # predicts data/raw/test.csv
    python predict.py purchases.csv    # any file with the columns of test.csv

Writes the Kaggle submission (ID, repeat_purchase_90d) and the spend predictions
(ID, repeat_purchase_90d, spend_next_90d) for the purchases predicted to return.
"""
import argparse

import joblib
import numpy as np
import pandas as pd

from src.cleaning import clean_purchases
from src.data import ROOT, load_config


def predict(purchases, classifier, regressor, config):
    """
    For every purchase: probability of a return, decision (threshold in config.yaml) and, only
    for the purchases predicted to return, the spend in the next 90 days. Each purchase is
    cleaned and predicted on its own: no row is dropped and no row uses another.
    """
    columns = config["columns"]
    clean = clean_purchases(purchases, config)
    probability = classifier.predict_proba(clean)[:, 1]
    decision = (probability >= config["final"]["classification"]["threshold"]).astype(int)
    spend = np.full(len(clean), np.nan)
    if decision.any():
        spend[decision == 1] = np.clip(regressor.predict(clean[decision == 1]), 0, None).round(2)
    return pd.DataFrame({columns["id"]: purchases[columns["id"]].to_numpy(), "probability": probability,
                         columns["classification_target"]: decision, columns["regression_target"]: spend})


def main():
    config = load_config()
    columns = config["columns"]
    parser = argparse.ArgumentParser(description="Predict a file of purchases with the saved models.")
    parser.add_argument("input", nargs="?", default=str(ROOT / config["data"]["test"]),
                        help="CSV with the columns of test.csv (default: the test data)")
    args = parser.parse_args()

    models_dir = ROOT / config["paths"]["models"]
    classifier = joblib.load(models_dir / "classifier.joblib")
    regressor = joblib.load(models_dir / "regressor.joblib")
    predictions = predict(pd.read_csv(args.input), classifier, regressor, config)

    outputs_dir = ROOT / config["paths"]["outputs"]
    outputs_dir.mkdir(exist_ok=True)
    submission = predictions[[columns["id"], columns["classification_target"]]]
    submission.to_csv(outputs_dir / config["paths"]["submission"], index=False)
    returning = predictions[predictions[columns["classification_target"]] == 1]
    returning[[columns["id"], columns["classification_target"], columns["regression_target"]]].to_csv(
        outputs_dir / config["paths"]["regression_predictions"], index=False)

    print(f"{len(predictions)} compras previstas, {len(returning)} com regresso previsto "
          f"({len(returning) / len(predictions):.1%})")
    print(f"Submissão do Kaggle: {config['paths']['outputs']}{config['paths']['submission']}")
    print(f"Previsões do gasto: {config['paths']['outputs']}{config['paths']['regression_predictions']}")


if __name__ == "__main__":
    main()
