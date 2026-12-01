"""Central place for paths and settings."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RAW_DATA = ROOT / "data" / "raw" / "customers.csv"
TRAIN_DATA = ROOT / "data" / "processed" / "train.csv"
TEST_DATA = ROOT / "data" / "processed" / "test.csv"
MODEL_PATH = ROOT / "models" / "model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"

TARGET = "churned"
NUMERIC_FEATURES = ["age", "monthly_spend", "tenure_months", "support_calls"]
CATEGORICAL_FEATURES = ["plan", "region"]

N_SAMPLES = 2000
TEST_SIZE = 0.2
RANDOM_STATE = 42
