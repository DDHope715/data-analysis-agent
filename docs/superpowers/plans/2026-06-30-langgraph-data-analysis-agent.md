# LangGraph 数据分析 Agent 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 基于 Python 3.12 + uv + Flask + LangGraph，实现一个通过 Function Calling 驱动 Qwen Max 按需调度数据清洗/特征提取/异常检测工具的练习 Agent，带 SSE 流式前端和 Docker Compose 部署。

**Architecture:** 自定义 LangGraph `StateGraph`，手写 `agent_node`（调 LLM）、`tool_node`（执行 Tool）、`fallback_node`（处理错误）三个节点，以及 `should_continue` / `handle_tool_result` 两个条件边函数构成 ReAct 循环。Flask 通过 `graph.stream()` 遍历事件，用 SSE 实时推送每步进度到浏览器。

**Tech Stack:** Python 3.12 · uv · Flask 3 · LangGraph 0.2 · langchain-openai · Qwen Max (DashScope OpenAI 兼容接口) · Loguru · numpy/pandas/scikit-learn · pytest · Docker Compose

## Global Constraints

- Python >= 3.12，uv 管理依赖，阿里云镜像（`https://mirrors.aliyun.com/pypi/simple/`）
- LLM：Qwen Max，通过 DashScope OpenAI 兼容接口（`https://dashscope.aliyuncs.com/compatible-mode/v1`）
- 所有环境变量通过 `.env` 加载，统一在 `app/config.py` 读取，其他模块不直接调用 `os.getenv`
- 日志：Loguru，console（INFO 彩色）+ 文件（DEBUG，`logs/app_YYYY-MM-DD.log`，按天轮转保留 7 天）
- Tool 输入/输出全部用 `str`（JSON 字符串）
- `GraphState["steps"]` 列表只追加不修改
- `recursion_limit=10` 防止 LLM 无限循环
- 测试不消耗真实 LLM API（mock LLM 响应）
- 所有 shell 脚本加 `chmod +x`，所有文件加 `set -e`

---

### Task 1: 项目脚手架

**Files:**
- Create: `pyproject.toml`
- Create: `uv.toml`
- Create: `.env.sample`
- Create: `.gitignore`
- Create: `Dockerfile`
- Create: `docker-compose.yml`
- Create: `deploy-1-build.sh`
- Create: `deploy-2-start.sh`
- Create: `deploy-3-stop.sh`
- Create: `deploy-4-check.sh`
- Create: `app/__init__.py`
- Create: `app/graph/__init__.py`
- Create: `app/templates/.gitkeep`
- Create: `data/__init__.py`
- Create: `tests/__init__.py`
- Create: `logs/.gitkeep`

**Interfaces:**
- Consumes: 无
- Produces: 可运行的 `uv sync` 环境；`docker compose build` 可通过

- [ ] **Step 1: 创建 `pyproject.toml`**

```toml
[project]
name = "data-analysis-agent"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "flask>=3.0",
    "langgraph>=0.2",
    "langchain-openai>=0.1",
    "langchain-core>=0.2",
    "numpy>=1.26",
    "pandas>=2.1",
    "scikit-learn>=1.4",
    "python-dotenv>=1.0",
    "loguru>=0.7",
]

[dependency-groups]
dev = [
    "pytest>=8.0",
    "pytest-mock>=3.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

- [ ] **Step 2: 创建 `uv.toml`（阿里云镜像）**

```toml
[[index]]
url = "https://mirrors.aliyun.com/pypi/simple/"
default = true
```

- [ ] **Step 3: 创建 `.env.sample`**

```env
# DashScope API 配置
DASHSCOPE_API_KEY=sk-your-api-key-here
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
MODEL_NAME=qwen-max

# LLM 调用参数
LLM_TEMPERATURE=0.0
LLM_MAX_TOKENS=4096

# Flask 配置
FLASK_DEBUG=true
FLASK_PORT=5000
```

- [ ] **Step 4: 创建 `.gitignore`**

```gitignore
.env
__pycache__/
*.pyc
.pytest_cache/
logs/*.log
.venv/
*.egg-info/
dist/
```

- [ ] **Step 5: 创建 `Dockerfile`**

```dockerfile
FROM python:3.12-slim

WORKDIR /workspace

RUN pip install uv -i https://mirrors.aliyun.com/pypi/simple/

COPY pyproject.toml uv.toml ./
RUN uv sync --no-dev

COPY . .

EXPOSE 5000
CMD ["uv", "run", "python", "-m", "app.server"]
```

- [ ] **Step 6: 创建 `docker-compose.yml`**

```yaml
services:
  app:
    build: .
    ports:
      - "5000:5000"
    volumes:
      - .:/workspace
      - ./logs:/workspace/logs
    env_file:
      - .env
    environment:
      - FLASK_DEBUG=true
```

- [ ] **Step 7: 创建四个部署脚本**

`deploy-1-build.sh`:
```bash
#!/usr/bin/env bash
set -e
[ ! -f .env ] && echo "[ERROR] .env 文件不存在，请先复制 .env.sample 并填写" && exit 1
echo "[BUILD] 构建镜像..."
docker compose build --no-cache
echo "[BUILD] 完成"
```

`deploy-2-start.sh`:
```bash
#!/usr/bin/env bash
set -e
echo "[START] 启动服务..."
docker compose up -d
echo "[START] 服务已启动：http://localhost:5000"
docker compose ps
```

`deploy-3-stop.sh`:
```bash
#!/usr/bin/env bash
set -e
echo "[STOP] 停止并移除容器..."
docker compose down
echo "[STOP] 完成"
```

`deploy-4-check.sh`:
```bash
#!/usr/bin/env bash
echo "=== 容器状态 ==="
docker compose ps
echo ""
echo "=== 最近 50 行日志 ==="
docker compose logs --tail=50 app
echo ""
echo "=== 日志文件列表 ==="
ls -lh logs/ 2>/dev/null || echo "logs/ 目录不存在或为空"
```

- [ ] **Step 8: 创建空包文件和目录**

```bash
mkdir -p app/graph app/templates data tests logs
touch app/__init__.py app/graph/__init__.py data/__init__.py tests/__init__.py
touch app/templates/.gitkeep logs/.gitkeep
chmod +x deploy-*.sh
```

- [ ] **Step 9: 安装依赖**

```bash
uv sync
```

Expected: 依赖下载完成，`.venv/` 目录生成，无报错。

- [ ] **Step 10: Commit**

```bash
git add .
git commit -m "chore: project scaffolding — pyproject, docker, deploy scripts"
```

---

### Task 2: 配置与日志模块

**Files:**
- Create: `app/config.py`
- Create: `app/logger.py`

**Interfaces:**
- Consumes: `.env` 文件
- Produces:
  - `app.config.settings` — `Settings` 实例，属性：`dashscope_api_key: str`、`dashscope_base_url: str`、`model_name: str`、`llm_temperature: float`、`llm_max_tokens: int`、`flask_debug: bool`、`flask_port: int`
  - `app.logger.setup_logger()` — 无返回值，初始化全局 Loguru 配置
  - `app.logger.get_logger(name: str) -> loguru.Logger` — 返回绑定了模块名的 logger

- [ ] **Step 1: 创建 `app/config.py`**

```python
from __future__ import annotations
from dataclasses import dataclass
from dotenv import load_dotenv
import os

load_dotenv()


@dataclass(frozen=True)
class Settings:
    dashscope_api_key: str
    dashscope_base_url: str
    model_name: str
    llm_temperature: float
    llm_max_tokens: int
    flask_debug: bool
    flask_port: int


def _load_settings() -> Settings:
    return Settings(
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY", ""),
        dashscope_base_url=os.getenv(
            "DASHSCOPE_BASE_URL",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
        ),
        model_name=os.getenv("MODEL_NAME", "qwen-max"),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
        llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "4096")),
        flask_debug=os.getenv("FLASK_DEBUG", "false").lower() == "true",
        flask_port=int(os.getenv("FLASK_PORT", "5000")),
    )


settings = _load_settings()
```

- [ ] **Step 2: 创建 `app/logger.py`**

```python
from __future__ import annotations
import sys
from loguru import logger


def setup_logger() -> None:
    logger.remove()

    logger.add(
        sys.stdout,
        level="INFO",
        format=(
            "<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>"
        ),
        colorize=True,
    )

    logger.add(
        "logs/app_{time:YYYY-MM-DD}.log",
        level="DEBUG",
        rotation="00:00",
        retention="7 days",
        encoding="utf-8",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {name}:{function}:{line} - {message}",
    )


def get_logger(name: str):
    return logger.bind(name=name)
```

- [ ] **Step 3: 验证模块可导入**

```bash
uv run python -c "from app.config import settings; print(settings.model_name)"
uv run python -c "from app.logger import setup_logger, get_logger; setup_logger(); get_logger('test').info('ok')"
```

Expected: 输出 `qwen-max`；输出带时间戳的 INFO 日志行。

- [ ] **Step 4: Commit**

```bash
git add app/config.py app/logger.py
git commit -m "feat: add config and loguru logger modules"
```

---

### Task 3: 示例数据集

**Files:**
- Create: `data/sample.py`
- Create: `tests/test_sample.py`

**Interfaces:**
- Consumes: numpy, pandas, scikit-learn
- Produces:
  - `data.sample.load_dataset(name: str) -> pd.DataFrame` — 返回含少量缺失值的 DataFrame；`name` 为 `"iris"` 或 `"timeseries"`；非法 `name` 抛出 `ValueError`
  - iris：150 行 × 4 个数值列，随机注入 5 个 NaN
  - timeseries：200 行 × 3 列（`timestamp`、`value`、`sensor_id`），含 5% 注入噪声异常点（值为均值 ± 5σ）

- [ ] **Step 1: 写失败测试 `tests/test_sample.py`**

```python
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
```

- [ ] **Step 2: 运行测试，确认失败**

```bash
uv run pytest tests/test_sample.py -v
```

Expected: FAILED — `ModuleNotFoundError: No module named 'data.sample'`

- [ ] **Step 3: 实现 `data/sample.py`**

```python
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
```

- [ ] **Step 4: 运行测试，确认通过**

```bash
uv run pytest tests/test_sample.py -v
```

Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add data/sample.py tests/test_sample.py
git commit -m "feat: add sample datasets (iris + timeseries)"
```

---

### Task 4: GraphState 定义

**Files:**
- Create: `app/graph/state.py`

**Interfaces:**
- Consumes: `langchain_core.messages.BaseMessage`
- Produces:
  - `app.graph.state.GraphState` — TypedDict，字段：`messages: Annotated[list[BaseMessage], add_messages]`、`dataset: str`、`threshold: float`、`tool_error: str | None`、`steps: list[str]`

- [ ] **Step 1: 创建 `app/graph/state.py`**

```python
from __future__ import annotations
from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages


class GraphState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    dataset: str
    threshold: float
    tool_error: str | None
    steps: list[str]
```

- [ ] **Step 2: 验证可导入**

```bash
uv run python -c "from app.graph.state import GraphState; print('ok')"
```

Expected: `ok`

- [ ] **Step 3: Commit**

```bash
git add app/graph/state.py
git commit -m "feat: define GraphState TypedDict"
```

---

### Task 5: 三个数据分析 Tool

**Files:**
- Create: `app/graph/tools.py`
- Create: `tests/test_tools.py`

**Interfaces:**
- Consumes: `data.sample.load_dataset`
- Produces:
  - `app.graph.tools.clean_data(dataset: str, strategy: str) -> str` — `@tool` 装饰，返回 JSON 字符串
  - `app.graph.tools.extract_features(data_json: str) -> str` — `@tool` 装饰，返回 JSON 字符串
  - `app.graph.tools.detect_anomalies(features_json: str, threshold: float) -> str` — `@tool` 装饰，返回 JSON 字符串
  - `app.graph.tools.TOOLS: list` — 三个 tool 的列表，供 builder.py 使用

- [ ] **Step 1: 写失败测试 `tests/test_tools.py`**

```python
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
```

- [ ] **Step 2: 运行测试，确认失败**

```bash
uv run pytest tests/test_tools.py -v
```

Expected: FAILED — `ImportError`

- [ ] **Step 3: 实现 `app/graph/tools.py`**

```python
from __future__ import annotations
import json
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

        df = pd.read_json(payload["data"], orient="records")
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

        df = pd.read_json(payload["data"], orient="records")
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
```

- [ ] **Step 4: 运行测试，确认通过**

```bash
uv run pytest tests/test_tools.py -v
```

Expected: 8 passed

- [ ] **Step 5: Commit**

```bash
git add app/graph/tools.py tests/test_tools.py
git commit -m "feat: implement three data analysis tools with tests"
```

---

### Task 6: LangGraph 图（节点 + 条件边 + 构建）

**Files:**
- Create: `app/graph/nodes.py`
- Create: `app/graph/builder.py`
- Create: `tests/test_graph.py`

**Interfaces:**
- Consumes:
  - `app.graph.state.GraphState`
  - `app.graph.tools.TOOLS`
  - `app.config.settings`
- Produces:
  - `app.graph.nodes.agent_node(state: GraphState) -> dict` — 调用 LLM，返回 `{"messages": [AIMessage], "steps": [...]}`
  - `app.graph.nodes.fallback_node(state: GraphState) -> dict` — 返回 `{"messages": [AIMessage], "tool_error": None, "steps": [...]}`
  - `app.graph.builder.should_continue(state: GraphState) -> str` — 返回 `"tool_node"` 或 `END`
  - `app.graph.builder.handle_tool_result(state: GraphState) -> str` — 返回 `"agent_node"` 或 `"fallback_node"`
  - `app.graph.builder.build_graph() -> CompiledStateGraph` — 返回编译好的图，可调用 `.stream()`

- [ ] **Step 1: 写失败测试 `tests/test_graph.py`**

```python
from unittest.mock import MagicMock, patch
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END
from app.graph.state import GraphState
from app.graph.builder import should_continue, handle_tool_result, build_graph


def _make_state(**kwargs) -> GraphState:
    defaults: GraphState = {
        "messages": [],
        "dataset": "iris",
        "threshold": 2.5,
        "tool_error": None,
        "steps": [],
    }
    defaults.update(kwargs)
    return defaults


def test_should_continue_with_tool_calls():
    tool_call = MagicMock()
    tool_call.id = "call_1"
    msg = AIMessage(content="", tool_calls=[tool_call])
    state = _make_state(messages=[msg])
    assert should_continue(state) == "tool_node"


def test_should_continue_no_tool_calls():
    msg = AIMessage(content="分析完成")
    state = _make_state(messages=[msg])
    assert should_continue(state) == END


def test_handle_tool_result_success():
    state = _make_state(tool_error=None)
    assert handle_tool_result(state) == "agent_node"


def test_handle_tool_result_error():
    state = _make_state(tool_error="Something went wrong")
    assert handle_tool_result(state) == "fallback_node"


def test_fallback_node_clears_error():
    from app.graph.nodes import fallback_node
    state = _make_state(tool_error="boom", steps=["step1"])
    result = fallback_node(state)
    assert result["tool_error"] is None
    assert any("[ERROR]" in s for s in result["steps"])


def test_graph_compiles():
    graph = build_graph()
    assert graph is not None


def test_graph_full_flow_mock_llm():
    """mock LLM 依次调用三个 Tool，最终输出结果。"""
    from langchain_core.messages import AIMessage
    import json

    graph = build_graph()

    call_sequence = [
        AIMessage(content="", tool_calls=[{
            "id": "call_1", "name": "clean_data",
            "args": {"dataset": "iris", "strategy": "mean"}
        }]),
        AIMessage(content="", tool_calls=[{
            "id": "call_2", "name": "extract_features",
            "args": {"data_json": "{}"}
        }]),
        AIMessage(content="分析完成，共发现异常点。"),
    ]
    call_iter = iter(call_sequence)

    with patch("app.graph.nodes._llm") as mock_llm:
        mock_llm.invoke.side_effect = lambda msgs, **kw: next(call_iter)
        initial_state = _make_state(
            messages=[HumanMessage(content="请分析 iris 数据集")],
            dataset="iris",
            threshold=2.5,
        )
        events = list(graph.stream(initial_state, config={"recursion_limit": 10}))
    assert len(events) > 0
```

- [ ] **Step 2: 运行测试，确认失败**

```bash
uv run pytest tests/test_graph.py -v
```

Expected: FAILED — `ImportError`

- [ ] **Step 3: 实现 `app/graph/nodes.py`**

```python
from __future__ import annotations
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from app.config import settings
from app.graph.state import GraphState
from app.graph.tools import TOOLS
from app.logger import get_logger

_log = get_logger(__name__)

_llm = ChatOpenAI(
    model=settings.model_name,
    temperature=settings.llm_temperature,
    max_tokens=settings.llm_max_tokens,
    openai_api_key=settings.dashscope_api_key,
    openai_api_base=settings.dashscope_base_url,
).bind_tools(TOOLS)


def agent_node(state: GraphState) -> dict:
    messages = state["messages"]
    _log.debug(f"agent_node: {len(messages)} messages in state")
    try:
        response = _llm.invoke(messages)
        _log.info(
            f"LLM response: tool_calls={[tc['name'] for tc in (response.tool_calls or [])]}"
        )
        new_steps = list(state.get("steps", []))
        if response.tool_calls:
            for tc in response.tool_calls:
                new_steps.append(f"LLM 决定调用 {tc['name']}")
        else:
            new_steps.append("LLM 推理完成，生成最终结论")
        return {"messages": [response], "steps": new_steps}
    except Exception as e:
        _log.error(f"agent_node LLM error: {e}")
        return {
            "messages": [AIMessage(content=f"LLM 调用失败: {e}")],
            "tool_error": str(e),
            "steps": list(state.get("steps", [])) + [f"LLM 调用失败: {e}"],
        }


def fallback_node(state: GraphState) -> dict:
    error = state.get("tool_error", "未知错误")
    _log.warning(f"fallback_node triggered: {error}")
    new_steps = list(state.get("steps", [])) + [f"[ERROR] {error}"]
    return {
        "messages": [AIMessage(content=f"分析链路遇到错误，已终止。错误信息：{error}")],
        "tool_error": None,
        "steps": new_steps,
    }
```

- [ ] **Step 4: 实现 `app/graph/builder.py`**

```python
from __future__ import annotations
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from app.graph.state import GraphState
from app.graph.tools import TOOLS
from app.graph.nodes import agent_node, fallback_node
from app.logger import get_logger

_log = get_logger(__name__)

tool_node = ToolNode(TOOLS)


def should_continue(state: GraphState) -> str:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tool_node"
    return END


def handle_tool_result(state: GraphState) -> str:
    if state.get("tool_error"):
        return "fallback_node"
    return "agent_node"


def build_graph():
    _log.debug("Building StateGraph...")
    graph = StateGraph(GraphState)

    graph.add_node("agent_node", agent_node)
    graph.add_node("tool_node", tool_node)
    graph.add_node("fallback_node", fallback_node)

    graph.add_edge(START, "agent_node")
    graph.add_conditional_edges("agent_node", should_continue,
                                {"tool_node": "tool_node", END: END})
    graph.add_conditional_edges("tool_node", handle_tool_result,
                                {"agent_node": "agent_node", "fallback_node": "fallback_node"})
    graph.add_edge("fallback_node", END)

    compiled = graph.compile()
    _log.info("StateGraph compiled successfully")
    return compiled
```

- [ ] **Step 5: 运行测试，确认通过**

```bash
uv run pytest tests/test_graph.py -v
```

Expected: 7 passed（前 6 个单元测试 + 1 个 mock 集成测试）

- [ ] **Step 6: Commit**

```bash
git add app/graph/nodes.py app/graph/builder.py tests/test_graph.py
git commit -m "feat: implement LangGraph nodes, conditional edges, and graph builder"
```

---

### Task 7: Flask 服务与 SSE 接口

**Files:**
- Create: `app/server.py`
- Create: `tests/test_api.py`

**Interfaces:**
- Consumes:
  - `app.graph.builder.build_graph()`
  - `app.config.settings`
  - `app.logger.setup_logger`, `get_logger`
- Produces:
  - `GET /` → 200, HTML
  - `POST /analyze` body `{"dataset": str, "threshold": float}` → `text/event-stream`
  - SSE 事件：`{"type": "step"|"result"|"error"|"done", "content": str}`

- [ ] **Step 1: 写失败测试 `tests/test_api.py`**

```python
import json
import pytest
from unittest.mock import patch, MagicMock
from app.server import create_app


@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_index_returns_html(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"html" in resp.data.lower()


def test_analyze_missing_dataset(client):
    resp = client.post("/analyze", json={"threshold": 2.5})
    assert resp.status_code == 400
    assert "dataset" in resp.get_json()["error"].lower()


def test_analyze_invalid_threshold(client):
    resp = client.post("/analyze", json={"dataset": "iris", "threshold": "bad"})
    assert resp.status_code == 400


def test_analyze_sse_stream(client):
    mock_graph = MagicMock()
    step_event = {"agent_node": MagicMock(steps=["LLM 决定调用 clean_data"], messages=[])}
    done_event = {"agent_node": MagicMock(
        steps=["LLM 推理完成，生成最终结论"],
        messages=[MagicMock(content="分析完成", tool_calls=[])]
    )}
    mock_graph.stream.return_value = iter([step_event, done_event])

    with patch("app.server._graph", mock_graph):
        resp = client.post("/analyze", json={"dataset": "iris", "threshold": 2.5})
        assert resp.status_code == 200
        assert resp.content_type == "text/event-stream; charset=utf-8"
        raw = resp.data.decode()
        events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data:")]
        types = [e["type"] for e in events]
        assert "done" in types


def test_analyze_sse_error_event(client):
    mock_graph = MagicMock()
    mock_graph.stream.side_effect = Exception("graph exploded")

    with patch("app.server._graph", mock_graph):
        resp = client.post("/analyze", json={"dataset": "iris", "threshold": 2.5})
        assert resp.status_code == 200
        raw = resp.data.decode()
        events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data:")]
        types = [e["type"] for e in events]
        assert "error" in types
```

- [ ] **Step 2: 运行测试，确认失败**

```bash
uv run pytest tests/test_api.py -v
```

Expected: FAILED — `ImportError`

- [ ] **Step 3: 实现 `app/server.py`**

```python
from __future__ import annotations
import json
from flask import Flask, Response, render_template, request, jsonify
from langchain_core.messages import AIMessage
from app.config import settings
from app.logger import setup_logger, get_logger
from app.graph.builder import build_graph

setup_logger()
_log = get_logger(__name__)
_graph = build_graph()


def create_app() -> Flask:
    app = Flask(__name__)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.post("/analyze")
    def analyze():
        body = request.get_json(silent=True) or {}

        if "dataset" not in body:
            return jsonify({"error": "Missing required field: dataset"}), 400
        try:
            threshold = float(body.get("threshold", 2.5))
        except (TypeError, ValueError):
            return jsonify({"error": "threshold must be a number"}), 400

        dataset = body["dataset"]
        _log.info(f"analyze request: dataset={dataset}, threshold={threshold}")

        def event_stream():
            from langchain_core.messages import HumanMessage
            initial_state = {
                "messages": [HumanMessage(
                    content=f"请对数据集 '{dataset}' 进行完整分析：先清洗数据（strategy=mean），"
                            f"再提取特征，最后用 threshold={threshold} 检测异常点，给出结论。"
                )],
                "dataset": dataset,
                "threshold": threshold,
                "tool_error": None,
                "steps": [],
            }
            seen_steps: list[str] = []
            try:
                for event in _graph.stream(initial_state, config={"recursion_limit": 10}):
                    for node_name, node_state in event.items():
                        current_steps = node_state.get("steps", [])
                        new_steps = current_steps[len(seen_steps):]
                        for step in new_steps:
                            _log.debug(f"SSE step: {step}")
                            yield f"data: {json.dumps({'type': 'step', 'content': step}, ensure_ascii=False)}\n\n"
                        seen_steps = list(current_steps)

                        messages = node_state.get("messages", [])
                        if messages:
                            last = messages[-1]
                            if isinstance(last, AIMessage) and last.content and not getattr(last, "tool_calls", None):
                                yield f"data: {json.dumps({'type': 'result', 'content': last.content}, ensure_ascii=False)}\n\n"

                yield f"data: {json.dumps({'type': 'done'})}\n\n"
            except Exception as e:
                _log.error(f"graph stream error: {e}")
                yield f"data: {json.dumps({'type': 'error', 'content': str(e)}, ensure_ascii=False)}\n\n"
                yield f"data: {json.dumps({'type': 'done'})}\n\n"

        return Response(event_stream(), mimetype="text/event-stream",
                        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=settings.flask_port, debug=settings.flask_debug)
```

- [ ] **Step 4: 运行测试，确认通过**

```bash
uv run pytest tests/test_api.py -v
```

Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add app/server.py tests/test_api.py
git commit -m "feat: implement Flask SSE server with /analyze endpoint"
```

---

### Task 8: Web UI

**Files:**
- Create: `app/templates/index.html`

**Interfaces:**
- Consumes: `POST /analyze` SSE 事件流
- Produces: 可在浏览器中操作的单页面，无外部 CDN 依赖（内联 CSS + JS）

- [ ] **Step 1: 删除占位文件，创建 `app/templates/index.html`**

```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>LangGraph 数据分析 Agent</title>
  <style>
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body { font-family: 'Segoe UI', system-ui, sans-serif; background: #f0f2f5; min-height: 100vh; }
    .container { max-width: 860px; margin: 0 auto; padding: 32px 16px; }
    h1 { font-size: 1.6rem; color: #1a1a2e; margin-bottom: 8px; }
    .subtitle { color: #666; margin-bottom: 28px; font-size: 0.9rem; }
    .card { background: #fff; border-radius: 12px; padding: 24px; box-shadow: 0 2px 8px rgba(0,0,0,.08); margin-bottom: 20px; }
    .form-row { display: flex; gap: 16px; flex-wrap: wrap; align-items: flex-end; }
    label { display: block; font-size: 0.85rem; color: #444; margin-bottom: 6px; font-weight: 500; }
    select, input[type=number] {
      padding: 9px 12px; border: 1px solid #d0d7de; border-radius: 8px;
      font-size: 0.95rem; width: 180px; outline: none; transition: border .2s;
    }
    select:focus, input:focus { border-color: #4a6cf7; }
    button {
      padding: 10px 24px; background: #4a6cf7; color: #fff; border: none;
      border-radius: 8px; cursor: pointer; font-size: 0.95rem; font-weight: 500;
      transition: background .2s, opacity .2s;
    }
    button:hover { background: #3a5ce7; }
    button:disabled { opacity: .5; cursor: not-allowed; }
    .log-box {
      background: #0f1117; color: #e2e8f0; border-radius: 8px;
      padding: 16px; min-height: 200px; max-height: 400px; overflow-y: auto;
      font-family: 'Courier New', monospace; font-size: 0.85rem; line-height: 1.6;
    }
    .log-box .step  { color: #63b3ed; }
    .log-box .result { color: #68d391; white-space: pre-wrap; }
    .log-box .error { color: #fc8181; }
    .log-box .ts    { color: #718096; margin-right: 8px; }
    .result-box { background: #f0fff4; border: 1px solid #9ae6b4; border-radius: 8px; padding: 16px; white-space: pre-wrap; font-size: 0.9rem; color: #276749; display: none; }
    .spinner { display: inline-block; width: 14px; height: 14px; border: 2px solid #fff; border-top-color: transparent; border-radius: 50%; animation: spin .7s linear infinite; margin-right: 8px; vertical-align: middle; }
    @keyframes spin { to { transform: rotate(360deg); } }
    .badge { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; }
    .badge-step   { background: #ebf8ff; color: #2b6cb0; }
    .badge-result { background: #f0fff4; color: #276749; }
    .badge-error  { background: #fff5f5; color: #c53030; }
  </style>
</head>
<body>
<div class="container">
  <h1>LangGraph 数据分析 Agent</h1>
  <p class="subtitle">LLM 通过 Function Calling 按需调度数据清洗、特征提取、异常检测</p>

  <div class="card">
    <div class="form-row">
      <div>
        <label for="dataset">数据集</label>
        <select id="dataset">
          <option value="iris">Iris（鸢尾花）</option>
          <option value="timeseries">Timeseries（时序）</option>
        </select>
      </div>
      <div>
        <label for="threshold">异常阈值（σ）</label>
        <input type="number" id="threshold" value="2.5" min="1" max="5" step="0.1">
      </div>
      <button id="btn" onclick="startAnalysis()">开始分析</button>
    </div>
  </div>

  <div class="card">
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:12px;">
      <span style="font-weight:600; color:#1a1a2e;">执行日志</span>
      <button onclick="clearLog()" style="background:#eee; color:#444; padding:4px 12px; font-size:0.8rem;">清空</button>
    </div>
    <div class="log-box" id="log"></div>
  </div>

  <div class="result-box" id="result"></div>
</div>

<script>
  let es = null;

  function ts() {
    return new Date().toLocaleTimeString('zh-CN', {hour12: false});
  }

  function appendLog(type, content) {
    const box = document.getElementById('log');
    const line = document.createElement('div');
    const badgeClass = type === 'step' ? 'badge-step' : type === 'error' ? 'badge-error' : 'badge-result';
    const label = type === 'step' ? 'STEP' : type === 'error' ? 'ERROR' : 'RESULT';
    line.innerHTML = `<span class="ts">${ts()}</span><span class="badge ${badgeClass}">${label}</span> <span class="${type}">${escHtml(content)}</span>`;
    box.appendChild(line);
    box.scrollTop = box.scrollHeight;
  }

  function escHtml(s) {
    return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  }

  function clearLog() {
    document.getElementById('log').innerHTML = '';
    const r = document.getElementById('result');
    r.style.display = 'none';
    r.textContent = '';
  }

  function setLoading(loading) {
    const btn = document.getElementById('btn');
    btn.disabled = loading;
    btn.innerHTML = loading ? '<span class="spinner"></span>分析中...' : '开始分析';
  }

  function startAnalysis() {
    if (es) { es.close(); es = null; }
    clearLog();
    setLoading(true);

    const dataset = document.getElementById('dataset').value;
    const threshold = parseFloat(document.getElementById('threshold').value);

    fetch('/analyze', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({dataset, threshold})
    }).then(resp => {
      if (!resp.ok) return resp.json().then(e => { throw new Error(e.error); });
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buf = '';

      function read() {
        reader.read().then(({done, value}) => {
          if (done) { setLoading(false); return; }
          buf += decoder.decode(value, {stream: true});
          const lines = buf.split('\n');
          buf = lines.pop();
          lines.forEach(line => {
            if (!line.startsWith('data:')) return;
            try {
              const ev = JSON.parse(line.slice(5).trim());
              if (ev.type === 'step')   appendLog('step', ev.content);
              if (ev.type === 'result') {
                appendLog('result', ev.content);
                const r = document.getElementById('result');
                r.textContent = ev.content;
                r.style.display = 'block';
              }
              if (ev.type === 'error')  appendLog('error', ev.content);
              if (ev.type === 'done')   setLoading(false);
            } catch(e) {}
          });
          read();
        });
      }
      read();
    }).catch(e => {
      appendLog('error', e.message);
      setLoading(false);
    });
  }
</script>
</body>
</html>
```

- [ ] **Step 2: 验证模板可渲染**

```bash
uv run python -c "
from app.server import create_app
app = create_app()
with app.test_client() as c:
    r = c.get('/')
    assert r.status_code == 200
    print('index.html OK, bytes:', len(r.data))
"
```

Expected: `index.html OK, bytes: <数字>`

- [ ] **Step 3: Commit**

```bash
git add app/templates/index.html
git commit -m "feat: add web UI with SSE streaming display"
```

---

### Task 9: 全量测试与最终收尾

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: 所有已实现模块

- [ ] **Step 1: 运行全部测试**

```bash
uv run pytest tests/ -v
```

Expected: 所有测试通过（test_sample: 5，test_tools: 8，test_graph: 7，test_api: 5，共 25 个）

- [ ] **Step 2: 本地启动验证（需要 .env 中有真实 API key）**

```bash
uv run python -m app.server
```

打开浏览器访问 `http://localhost:5000`，选择 `iris`，点击"开始分析"，观察 SSE 步骤日志逐行出现。

- [ ] **Step 3: 编写 `README.md`**

```markdown
# LangGraph 数据分析 Agent

基于 Python 3.12 + uv + Flask + LangGraph 的练习项目。LLM 通过 Function Calling 按需调度数据清洗、特征提取、异常检测三个工具，Flask SSE 接口实时推送执行过程。

## 快速开始

### 本地运行

```bash
cp .env.sample .env   # 填入 DASHSCOPE_API_KEY
uv sync
uv run python -m app.server
# 浏览器打开 http://localhost:5000
```

### Docker 运行

```bash
cp .env.sample .env   # 填入 DASHSCOPE_API_KEY
./deploy-1-build.sh
./deploy-2-start.sh
# 浏览器打开 http://localhost:5000
./deploy-4-check.sh   # 查看运行状态
./deploy-3-stop.sh    # 停止服务
```

### 运行测试

```bash
uv run pytest tests/ -v
```

## 技术要点

- `app/graph/builder.py`：手写 StateGraph，`should_continue` / `handle_tool_result` 两个条件边
- `app/graph/nodes.py`：`agent_node`（LLM 推理）、`fallback_node`（错误处理）
- `app/graph/tools.py`：三个 `@tool` 装饰的数据分析函数
- `app/server.py`：Flask SSE，`graph.stream()` 增量推送事件
- 日志：Loguru，console + `logs/app_YYYY-MM-DD.log`
```

- [ ] **Step 4: 最终 commit**

```bash
git add README.md
git commit -m "docs: add README with quickstart and architecture notes"
```
