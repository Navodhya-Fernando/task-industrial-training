"""Predict churn for new customers in a CSV.

Usage:
    python -m src.predict path/to/new_customers.csv
"""
import sys

import joblib
import pandas as pd

from src.config import CATEGORICAL_FEATURES, MODEL_PATH, NUMERIC_FEATURES


def predict(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    model = joblib.load(MODEL_PATH)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    df["churn_probability"] = model.predict_proba(X)[:, 1].round(3)
    df["prediction"] = model.predict(X)
    return df


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python -m src.predict path/to/file.csv")
    print(predict(sys.argv[1]).to_string(index=False))
