"""Evaluate the saved model on the test set and write reports/metrics.json."""
import json

import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score)

from src.config import (CATEGORICAL_FEATURES, METRICS_PATH, MODEL_PATH,
                        NUMERIC_FEATURES, TARGET, TEST_DATA)


def evaluate():
    df = pd.read_csv(TEST_DATA)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    model = joblib.load(MODEL_PATH)
    preds = model.predict(X)
    probs = model.predict_proba(X)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y, preds), 4),
        "f1": round(f1_score(y, preds), 4),
        "roc_auc": round(roc_auc_score(y, probs), 4),
        "confusion_matrix": confusion_matrix(y, preds).tolist(),
    }

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    print(classification_report(y, preds, target_names=["stayed", "churned"]))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    evaluate()
