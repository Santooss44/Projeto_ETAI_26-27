"""
Training of the two final models, from the raw data to the saved models (the choices are in
config.yaml, section `final`). Run from the project folder:

    python main.py
"""
import joblib

from src.cleaning import prepare_training_data
from src.data import ROOT, load_config, load_data
from src.features import model_feature_columns
from src.model import final_pipeline
from src.preprocessing import split_feature_columns


def main():
    config = load_config()
    columns = config["columns"]
    returned, spend = columns["classification_target"], columns["regression_target"]

    # Cleaning of the training data (decisions 3, 4, 8, 9 and 11)
    train_raw, _, customers = load_data(config)
    train = prepare_training_data(train_raw, config)
    numeric, categorical = model_feature_columns(*split_feature_columns(train, config), config)
    X = train.drop(columns=[returned, spend])

    # Classification: every purchase. Regression: purchases followed by a return with a known spend
    classifier = final_pipeline("classification", numeric, categorical, customers, config).fit(X, train[returned])
    spenders = ((train[returned] == 1) & train[spend].notna()).to_numpy()
    regressor = final_pipeline("regression", numeric, categorical, customers, config).fit(X[spenders],
                                                                                         train.loc[spenders, spend])

    models_dir = ROOT / config["paths"]["models"]
    models_dir.mkdir(exist_ok=True)
    joblib.dump(classifier, models_dir / "classifier.joblib")
    joblib.dump(regressor, models_dir / "regressor.joblib")
    print(f"Classificação: {config['final']['classification']['algorithm']} treinado com {len(X)} compras")
    print(f"Regressão: reta com correção ({config['final']['regression']['algorithm']}) treinada com {spenders.sum()} compras")
    print(f"Modelos gravados em {config['paths']['models']}")


if __name__ == "__main__":
    main()
