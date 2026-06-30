import json
import pytest
from app.graph.tools import clean_data, extract_features, detect_anomalies


def test_clean_data_iris_mean():
    result = json.loads(clean_data.invoke({"dataset": "iris", "strategy": "mean"}))
    assert result["rows"] == 150
    assert result["nulls_filled"] == 5
    assert result["strategy"] == "mean"


def test_clean_data_iris_drop():
    result = json.loads(clean_data.invoke({"dataset": "iris", "strategy": "drop"}))
    assert result["rows"] < 150
    assert result["strategy"] == "drop"


def test_clean_data_timeseries():
    result = json.loads(clean_data.invoke({"dataset": "timeseries", "strategy": "mean"}))
    assert result["rows"] == 200


def test_clean_data_invalid_dataset():
    result = json.loads(clean_data.invoke({"dataset": "bad", "strategy": "mean"}))
    assert "error" in result


def test_extract_features_valid():
    cleaned = clean_data.invoke({"dataset": "iris", "strategy": "mean"})
    result = json.loads(extract_features.invoke({"data_json": cleaned}))
    assert "columns" in result
    for col_stats in result["columns"].values():
        assert "mean" in col_stats
        assert "std" in col_stats
        assert "min" in col_stats
        assert "max" in col_stats


def test_extract_features_invalid_json():
    result = json.loads(extract_features.invoke({"data_json": "not-json"}))
    assert "error" in result


def test_detect_anomalies_finds_injected():
    cleaned = clean_data.invoke({"dataset": "timeseries", "strategy": "mean"})
    features = extract_features.invoke({"data_json": cleaned})
    result = json.loads(detect_anomalies.invoke({"features_json": features, "threshold": 3.0}))
    assert result["total_anomalies"] >= 5


def test_detect_anomalies_threshold():
    cleaned = clean_data.invoke({"dataset": "timeseries", "strategy": "mean"})
    features = extract_features.invoke({"data_json": cleaned})
    result_strict = json.loads(detect_anomalies.invoke({"features_json": features, "threshold": 4.0}))
    result_loose = json.loads(detect_anomalies.invoke({"features_json": features, "threshold": 2.0}))
    assert result_loose["total_anomalies"] >= result_strict["total_anomalies"]
