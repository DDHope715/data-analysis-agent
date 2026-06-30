import pytest
import pandas as pd
import numpy as np
from data.sample import load_dataset


def test_load_iris_shape():
    df = load_dataset("iris")
    assert df.shape == (150, 4)


def test_load_iris_has_nulls():
    df = load_dataset("iris")
    assert df.isnull().sum().sum() == 5


def test_load_timeseries_shape():
    df = load_dataset("timeseries")
    assert df.shape == (200, 3)
    assert list(df.columns) == ["timestamp", "value", "sensor_id"]


def test_load_timeseries_has_anomalies():
    df = load_dataset("timeseries")
    mean = df["value"].mean()
    std = df["value"].std()
    anomalies = df[(df["value"] > mean + 4 * std) | (df["value"] < mean - 4 * std)]
    assert len(anomalies) >= 5


def test_load_invalid_dataset():
    with pytest.raises(ValueError, match="Unknown dataset"):
        load_dataset("nonexistent")
