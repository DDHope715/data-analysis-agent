# LangGraph 数据分析 Agent 设计文档

**日期：** 2026-05-30  
**技术栈：** Python 3.12 · uv · Flask · LangGraph · Qwen Max (DashScope)  
**项目性质：** 练习项目，学习 LangGraph StateGraph + Function Calling 调度

---

## 1. 目标

实现一个基于 LangGraph `StateGraph` 的数据分析 Agent：

- 将数据清洗、特征提取、异常检测封装为独立 LangChain Tool
- 通过 Function Calling 驱动 Qwen Max LLM 按需调度 Tool（ReAct 模式）
- 加入条件分支与 fallback 节点处理工具调用失败
- Flask 接口层通过 SSE（Server-Sent Events）支持前端实时观察分析链路执行过程

---

## 2. 整体架构

### 2.1 项目结构

```
data-analysis-agent/
├── pyproject.toml              # uv 管理的依赖
├── .env.example                # 环境变量模板
├── app/
│   ├── __init__.py
│   ├── config.py               # 从 .env 读取所有配置常量，统一出口
│   ├── server.py               # Flask 入口，SSE 接口
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── state.py            # GraphState TypedDict 定义
│   │   ├── nodes.py            # agent_node、fallback_node
│   │   ├── tools.py            # 三个 Tool 的实现
│   │   └── builder.py          # StateGraph 构建与编译
│   └── templates/
│       └── index.html          # Web UI，EventSource 消费 SSE
└── data/
    └── sample.py               # 生成示例数据集的工具函数
```



### 2.2 数据流

```
Browser
  │  POST /analyze  {dataset, threshold}
  ▼
Flask server.py
  │  构造初始 HumanMessage，调用 graph.stream()
  ▼
LangGraph StateGraph
  │
  ├─ agent_node ─── Qwen Max LLM 推理（带 tools 绑定）
  │      │          Function Calling 决定调用哪个 Tool
  │      ▼
  ├─ tool_node ──── 执行 Tool 函数
  │   ├── clean_data
  │   ├── extract_features
  │   └── detect_anomalies
  │      │
  │      ├─ 成功 → 回到 agent_node（继续 ReAct 循环）
  │      └─ 失败 → fallback_node（记录错误，终止）
  │
  └─ END ─────────── 汇总最终结果
  │
  ▼
SSE 事件流 → Browser 实时展示每步进度
```

---



## 3. LangGraph 图结构



### 3.1 节点定义


| 节点              | 职责                                                     |
| --------------- | ------------------------------------------------------ |
| `agent_node`    | 调用 LLM，生成 AIMessage（含 tool_calls 或纯文本）                 |
| `tool_node`     | `ToolNode(tools)` 预置实现，执行 tool_calls 中的函数，捕获异常写入 state |
| `fallback_node` | 读取 tool_error，生成错误 AIMessage，路由到 END                   |




### 3.2 边与条件分支

```python
# 从 agent_node 出发的条件边
def should_continue(state: GraphState) -> str:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tool_node"
    return END

# 从 tool_node 出发的条件边
def handle_tool_result(state: GraphState) -> str:
    if state.get("tool_error"):
        return "fallback_node"
    return "agent_node"

# 图结构
graph.add_node("agent_node", agent_node)
graph.add_node("tool_node", tool_node)
graph.add_node("fallback_node", fallback_node)

graph.add_edge(START, "agent_node")
graph.add_conditional_edges("agent_node", should_continue)
graph.add_conditional_edges("tool_node", handle_tool_result)
graph.add_edge("fallback_node", END)
```

递归上限设置为 `recursion_limit=10`，防止 LLM 陷入无限循环。

---



## 4. GraphState

```python
class GraphState(TypedDict):
    messages:   Annotated[list[BaseMessage], add_messages]
    dataset:    str         # 使用的示例数据集名称（"iris" | "timeseries"）
    threshold:  float       # 异常检测阈值，默认 2.5（±N 倍标准差）
    tool_error: str | None  # 最近一次工具失败的错误信息
    steps:      list[str]   # 已执行步骤日志，用于 SSE 增量推送
```

`steps` 列表只追加不修改，Flask 层通过对比前后快照获取新增条目并推送 SSE 事件。

---



## 5. 三个 Tool



### 5.1 `clean_data`

- **描述：** 加载指定示例数据集，处理缺失值，返回清洗后数据的 JSON 摘要
- **签名：** `clean_data(dataset: str, strategy: str) -> str`
  - `dataset`：数据集名称，`"iris"` 或 `"timeseries"`
  - `strategy`：缺失值处理策略，`"mean"`（均值填充）或 `"drop"`（删除行）
- **输出：** JSON 字符串，包含行数、列数、各列统计摘要、缺失值处理报告



### 5.2 `extract_features`

- **描述：** 对清洗后的数据计算统计特征
- **签名：** `extract_features(data_json: str) -> str`
  - `data_json`：`clean_data` 返回的 JSON 字符串
- **输出：** JSON 字符串，包含各数值列的均值、标准差、最小值、最大值、相关系数矩阵



### 5.3 `detect_anomalies`

- **描述：** 基于 ±N 倍标准差统计方法检测数值列中的异常点
- **签名：** `detect_anomalies(features_json: str, threshold: float) -> str`
  - `features_json`：`extract_features` 返回的 JSON 字符串
  - `threshold`：标准差倍数阈值（默认 2.5）
- **输出：** JSON 字符串，包含异常点索引列表、各列异常数量、整体异常率

**共同约定：** 所有 Tool 的输入输出均为 `str`（JSON 字符串），便于 LLM Function Calling 序列化。

---



## 6. 示例数据集


| 名称           | 来源                    | 说明                            |
| ------------ | --------------------- | ----------------------------- |
| `iris`       | sklearn `load_iris()` | 150 行 × 4 特征，注入约 5 个缺失值用于演示清洗 |
| `timeseries` | numpy 随机生成            | 200 行时序数据，含 5% 注入的随机噪声异常点     |


---



## 7. Flask 接口层



### 7.1 接口定义

```
GET  /                     → 返回 index.html Web UI
POST /analyze              → 启动分析链路，返回 SSE 事件流
     Body: { "dataset": "iris", "threshold": 2.5 }
```



### 7.2 SSE 事件格式

```
data: {"type": "step",   "content": "正在调用 clean_data..."}
data: {"type": "step",   "content": "数据清洗完成，共 150 行"}
data: {"type": "step",   "content": "正在调用 extract_features..."}
data: {"type": "step",   "content": "特征提取完成"}
data: {"type": "step",   "content": "正在调用 detect_anomalies..."}
data: {"type": "result", "content": "发现 3 个异常点（异常率 2%）..."}
data: {"type": "error",  "content": "工具调用失败：..."}   # fallback 触发时
data: {"type": "done"}
```



### 7.3 前端行为

- 页面提供数据集选择（iris / timeseries）和阈值输入框
- 点击"开始分析"后，`EventSource` 监听 SSE 流
- 每收到 `step` 事件追加一行进度日志（带时间戳）
- 收到 `result` 事件展示最终分析报告（高亮显示）
- 收到 `error` 事件展示红色错误提示
- 收到 `done` 事件隐藏 loading 状态，启用按钮

---



## 8. 错误处理


| 场景                  | 处理方式                                                          |
| ------------------- | ------------------------------------------------------------- |
| Tool 函数内部抛出异常       | `ToolNode` 捕获，写入 `state["tool_error"]`，条件边路由到 `fallback_node` |
| LLM API 超时 / 网络错误   | `agent_node` 捕获，写入 `tool_error`，路由到 `fallback_node`           |
| LLM 返回非合法 tool_call | `agent_node` 作为普通 AIMessage 处理，自然进入 END                       |
| 前端参数缺失或非法           | Flask 校验层返回 400 JSON 错误，不进入 graph                             |
| ReAct 循环超限          | `recursion_limit=10` 触发异常，Flask 层捕获，推送 SSE error 事件           |


---



## 9. 依赖

```toml
[project]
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
]
```

### uv 阿里云镜像配置

在项目根目录创建 `uv.toml`，将阿里云镜像设为默认 PyPI 源：

```toml
# uv.toml
[[index]]
url = "https://mirrors.aliyun.com/pypi/simple/"
default = true
```

也可通过环境变量全局生效（无需 `uv.toml`）：

```env
UV_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/
```

推荐使用 `uv.toml` 方式，与项目绑定，团队成员 clone 后开箱即用。

---



## 10. 环境变量

通过 `.env` 文件管理 LLM 相关常量，`.env.sample` 作为模板提交到版本库，`.env` 写入 `.gitignore` 不提交。

**`.env.sample`（提交到 git）：**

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

**`.env`（本地填写真实值，不提交）：**

```env
DASHSCOPE_API_KEY=sk-xxxxxxxxxxxxxx
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
MODEL_NAME=qwen-max
LLM_TEMPERATURE=0.0
LLM_MAX_TOKENS=4096
FLASK_DEBUG=true
FLASK_PORT=5000
```

代码中通过 `python-dotenv` 加载，LLM 常量统一在 `app/config.py` 中读取，其他模块从 `config` 导入，不直接调用 `os.getenv`。

---



## 11. 不在范围内

- 用户认证 / 权限管理
- 数据持久化（每次请求独立的内存状态）
- 生产级部署配置（Gunicorn、Nginx 等）
- 多用户并发（单进程 Flask dev server 用于练习）

