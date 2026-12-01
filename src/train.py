"""Train a logistic-regression pipeline and save it to models/."""
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import (CATEGORICAL_FEATURES, MODEL_PATH, NUMERIC_FEATURES,
                        TARGET, TRAIN_DATA)
from src.preprocess import build_preprocessor


def train():
    df = pd.read_csv(TRAIN_DATA)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    model = Pipeline([
        ("preprocess", build_preprocessor()),
        ("clf", LogisticRegression(max_iter=1000)),
    ])
    model.fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
