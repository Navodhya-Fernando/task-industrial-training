# Simple Classification Model (Synthetic Churn Data)

A minimal, end-to-end binary classifier that predicts whether a customer will **churn**,
trained on a synthetic CSV dataset.

## Folder structure

```
simple_classifier/
├── data/
│   ├── raw/                      # generated customers.csv
│   ├── processed/                # train.csv / test.csv
│   └── sample_new_customers.csv  # example input for predictions
├── models/                       # saved model.joblib
├── notebooks/                    # for exploration (empty)
├── reports/                      # metrics.json
├── src/
│   ├── config.py                 # paths, feature lists, settings
│   ├── generate_data.py          # creates the synthetic CSV
│   ├── preprocess.py             # train/test split + scaling/encoding
│   ├── train.py                  # trains LogisticRegression pipeline
│   ├── evaluate.py               # accuracy, F1, ROC-AUC, confusion matrix
│   └── predict.py                # score a new CSV
├── main.py                       # runs the whole pipeline
└── requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt
python main.py                                       # generate -> split -> train -> evaluate
python -m src.predict data/sample_new_customers.csv  # predict on new rows
```

You can also run each step on its own:
`python -m src.generate_data`, `python -m src.preprocess`, `python -m src.train`, `python -m src.evaluate`.

## Data

| column | type | description |
|---|---|---|
| age | int | 18–69 |
| monthly_spend | float | monthly bill |
| tenure_months | int | months as a customer |
| support_calls | int | support tickets raised |
| plan | category | basic / standard / premium |
| region | category | north / south / east / west |
| churned | 0/1 | **target** |

Churn is driven mostly by more support calls, shorter tenure and the basic plan; `region` and `age`
are deliberate noise features.

## Swapping things out

- **Different model:** change `LogisticRegression` in `src/train.py` (e.g. `RandomForestClassifier`).
- **Your own data:** drop a CSV at `data/raw/customers.csv` and update the feature lists in `src/config.py`.
