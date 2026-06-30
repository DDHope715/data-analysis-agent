from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris


def load_dataset(name: str) -> pd.DataFrame:
    if name == "iris":
        return _load_iris()
    if name == "timeseries":
        return _load_timeseries()
    raise ValueError(f"Unknown dataset: {name!r}. Choose 'iris' or 'timeseries'.")


def _load_iris() -> pd.DataFrame:
    data = load_iris()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    rng = np.random.default_rng(42)
    for _ in range(5):
        r = rng.integers(0, len(df))
        c = rng.integers(0, df.shape[1])
        df.iat[r, c] = np.nan
    return df


def _load_timeseries() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 200
    values = rng.normal(loc=10.0, scale=1.0, size=n)
    anomaly_idx = rng.choice(n, size=10, replace=False)
    values[anomaly_idx] += rng.choice([-1, 1], size=10) * rng.uniform(6, 8, size=10)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=n, freq="h"),
        "value": values,
        "sensor_id": rng.integers(1, 4, size=n),
    })
    return df
