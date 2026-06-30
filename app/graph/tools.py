from __future__ import annotations
import json
from io import StringIO
import numpy as np
import pandas as pd
from langchain_core.tools import tool
from data.sample import load_dataset
from app.logger import get_logger

_log = get_logger(__name__)


@tool
def clean_data(dataset: str, strategy: str) -> str:
    """加载示例数据集并处理缺失值。
    dataset: 数据集名称，'iris' 或 'timeseries'。
    strategy: 缺失值处理策略，'mean'（均值填充）或 'drop'（删除行）。
    返回清洗后数据的 JSON 摘要，含 rows、columns、nulls_filled、strategy、data 字段。
    """
    _log.info(f"clean_data called: dataset={dataset}, strategy={strategy}")
    try:
        df = load_dataset(dataset)
        nulls_before = int(df.isnull().sum().sum())

        if strategy == "mean":
            numeric_cols = df.select_dtypes(include="number").columns
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())
            nulls_filled = nulls_before
        elif strategy == "drop":
            original_rows = len(df)
            df = df.dropna()
            nulls_filled = original_rows - len(df)
        else:
            return json.dumps({"error": f"Unknown strategy: {strategy!r}. Use 'mean' or 'drop'."})

        result = {
            "rows": len(df),
            "columns": list(df.columns),
            "nulls_filled": nulls_filled,
            "strategy": strategy,
            "data": df.to_json(orient="records", date_format="iso"),
        }
        _log.debug(f"clean_data done: {len(df)} rows")
        return json.dumps(result)
    except ValueError as e:
        _log.error(f"clean_data error: {e}")
        return json.dumps({"error": str(e)})


@tool
def extract_features(data_json: str) -> str:
    """对清洗后的数据计算统计特征。
    data_json: clean_data 工具返回的 JSON 字符串。
    返回各数值列的均值、标准差、最小值、最大值及列间相关系数矩阵的 JSON。
    """
    _log.info("extract_features called")
    try:
        payload = json.loads(data_json)
        if "error" in payload:
            return json.dumps({"error": f"Upstream error: {payload['error']}"})

        df = pd.read_json(StringIO(payload["data"]), orient="records")
        numeric_df = df.select_dtypes(include="number")

        columns_stats: dict = {}
        for col in numeric_df.columns:
            columns_stats[col] = {
                "mean": round(float(numeric_df[col].mean()), 4),
                "std": round(float(numeric_df[col].std()), 4),
                "min": round(float(numeric_df[col].min()), 4),
                "max": round(float(numeric_df[col].max()), 4),
            }

        corr = numeric_df.corr().round(4).to_dict()

        result = {
            "rows": len(df),
            "numeric_columns": list(numeric_df.columns),
            "columns": columns_stats,
            "correlation": corr,
            "data": payload["data"],
        }
        _log.debug(f"extract_features done: {len(numeric_df.columns)} numeric columns")
        return json.dumps(result)
    except (json.JSONDecodeError, KeyError) as e:
        _log.error(f"extract_features error: {e}")
        return json.dumps({"error": f"Failed to parse data_json: {e}"})


@tool
def detect_anomalies(features_json: str, threshold: float) -> str:
    """基于 ±N 倍标准差统计方法检测数值列中的异常点。
    features_json: extract_features 工具返回的 JSON 字符串。
    threshold: 标准差倍数阈值，超出 mean ± threshold*std 的点视为异常（建议 2.0~3.0）。
    返回各列异常数量、异常点索引列表和整体异常率的 JSON。
    """
    _log.info(f"detect_anomalies called: threshold={threshold}")
    try:
        payload = json.loads(features_json)
        if "error" in payload:
            return json.dumps({"error": f"Upstream error: {payload['error']}"})

        df = pd.read_json(StringIO(payload["data"]), orient="records")
        numeric_df = df.select_dtypes(include="number")
        col_stats = payload["columns"]

        anomaly_indices: set[int] = set()
        per_column: dict = {}

        for col in numeric_df.columns:
            if col not in col_stats:
                continue
            mean = col_stats[col]["mean"]
            std = col_stats[col]["std"]
            if std == 0:
                per_column[col] = 0
                continue
            mask = (numeric_df[col] - mean).abs() > threshold * std
            indices = numeric_df[mask].index.tolist()
            per_column[col] = len(indices)
            anomaly_indices.update(indices)

        anomaly_rate = round(len(anomaly_indices) / len(df) * 100, 2) if len(df) > 0 else 0.0
        result = {
            "total_anomalies": len(anomaly_indices),
            "anomaly_rate_pct": anomaly_rate,
            "anomaly_indices": sorted(anomaly_indices),
            "per_column": per_column,
            "threshold": threshold,
        }
        _log.info(f"detect_anomalies done: {len(anomaly_indices)} anomalies ({anomaly_rate}%)")
        return json.dumps(result)
    except (json.JSONDecodeError, KeyError) as e:
        _log.error(f"detect_anomalies error: {e}")
        return json.dumps({"error": f"Failed to parse features_json: {e}"})


TOOLS = [clean_data, extract_features, detect_anomalies]
