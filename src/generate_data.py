"""Create a synthetic customer-churn CSV in data/raw/."""
import numpy as np
import pandas as pd

from src.config import N_SAMPLES, RANDOM_STATE, RAW_DATA


def make_dataset(n: int = N_SAMPLES, seed: int = RANDOM_STATE) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 70, n)
    monthly_spend = rng.normal(50, 20, n).clip(5, 200).round(2)
    tenure_months = rng.integers(1, 72, n)
    support_calls = rng.poisson(2, n)
    plan = rng.choice(["basic", "standard", "premium"], n, p=[0.5, 0.3, 0.2])
    region = rng.choice(["north", "south", "east", "west"], n)

    # Hidden rule that makes churn learnable (plus noise)
    logit = (
        -1.0
        + 0.45 * support_calls
        - 0.04 * tenure_months
        + 0.01 * (monthly_spend - 50)
        + np.where(plan == "basic", 0.8, 0.0)
        - np.where(plan == "premium", 0.6, 0.0)
        + rng.normal(0, 0.5, n)
    )
    churned = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)

    return pd.DataFrame({
        "customer_id": np.arange(1, n + 1),
        "age": age,
        "monthly_spend": monthly_spend,
        "tenure_months": tenure_months,
        "support_calls": support_calls,
        "plan": plan,
        "region": region,
        "churned": churned,
    })


def main():
    RAW_DATA.parent.mkdir(parents=True, exist_ok=True)
    df = make_dataset()
    df.to_csv(RAW_DATA, index=False)
    print(f"Saved {len(df)} rows to {RAW_DATA} (churn rate {df.churned.mean():.1%})")


if __name__ == "__main__":
    main()
