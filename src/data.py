"""
Load the project configuration and the datasets.
"""
from pathlib import Path

import pandas as pd
import yaml

# Project root directory (the folder that contains config.yaml)
ROOT = Path(__file__).resolve().parents[1]


def load_config(path=ROOT / "config.yaml"):
    """Read the project configuration."""
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def load_data(config):
    """Read the training, test and customer files listed in the configuration."""
    train = pd.read_csv(ROOT / config["data"]["train"])
    test = pd.read_csv(ROOT / config["data"]["test"])
    customers = pd.read_csv(ROOT / config["data"]["customers"])
    return train, test, customers
