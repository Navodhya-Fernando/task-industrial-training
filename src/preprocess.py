"""Split raw CSV into train/test and build the preprocessing transformer."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, RANDOM_STATE,
                        RAW_DATA, TARGET, TEST_DATA, TEST_SIZE, TRAIN_DATA)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
    ])


def split_data():
    df = pd.read_csv(RAW_DATA)
    train, test = train_test_split(
        df, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=df[TARGET]
    )
    TRAIN_DATA.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(TRAIN_DATA, index=False)
    test.to_csv(TEST_DATA, index=False)
    print(f"Train: {len(train)} rows -> {TRAIN_DATA}")
    print(f"Test:  {len(test)} rows -> {TEST_DATA}")


if __name__ == "__main__":
    split_data()
