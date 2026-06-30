# LangGraph 数据分析 Agent

基于 **Python 3.12 + uv + Flask + LangGraph** 的练习项目。

LLM（Qwen Max）通过 **Function Calling** 按需调度三个数据分析工具，Flask SSE 接口将每一步执行过程实时推送到浏览器。

## 功能亮点

- **LangGraph StateGraph**：手写 `agent_node`（LLM 推理）、`tool_node`（工具执行）、`fallback_node`（错误处理）
- **ReAct 调度循环**：LLM 通过 Function Calling 自主决定依次调用哪个工具
- **条件分支**：`should_continue` / `handle_tool_result` 两个条件边，工具失败自动路由到 `fallback_node`
- **SSE 流式前端**：实时展示每步执行日志，无需等待全部完成
- **Loguru 日志**：Console（彩色 INFO）+ 文件（DEBUG，按天轮转）
- **Docker Compose** 一键部署

## 快速开始

### 本地运行

```bash
cp .env.sample .env        # 填入 DASHSCOPE_API_KEY
uv sync
uv run python -m app.server
# 浏览器打开 http://localhost:5000
```

### Docker 运行

```bash
cp .env.sample .env        # 填入 DASHSCOPE_API_KEY
./deploy-1-build.sh        # 构建镜像
./deploy-2-start.sh        # 启动（后台）
# 浏览器打开 http://localhost:5000
./deploy-4-check.sh        # 查看运行状态与日志
./deploy-3-stop.sh         # 停止服务
```

### 运行测试

```bash
uv run pytest tests/ -v    # 25 个测试，不消耗真实 API
```

## 项目结构

```
app/
├── config.py          # 从 .env 读取所有配置常量
├── logger.py          # Loguru 初始化（console + 文件）
├── server.py          # Flask 入口，SSE /analyze 接口
└── graph/
    ├── state.py       # GraphState TypedDict
    ├── tools.py       # clean_data / extract_features / detect_anomalies
    ├── nodes.py       # agent_node / fallback_node
    └── builder.py     # StateGraph 构建、条件边、编译
data/
└── sample.py          # 内置示例数据集（iris / timeseries）
tests/
├── test_sample.py     # 数据集单元测试（5）
├── test_tools.py      # Tool 单元测试（8）
├── test_graph.py      # 图结构测试，mock LLM（7）
└── test_api.py        # Flask 接口测试（5）
```

## LangGraph 图结构

```
START → agent_node ──[有 tool_calls]──→ tool_node ──[成功]──→ agent_node
                   └──[无 tool_calls]──→ END        └──[失败]──→ fallback_node → END
```

## 环境变量

参考 `.env.sample`，主要配置项：

| 变量 | 说明 | 默认值 |
|---|---|---|
| `DASHSCOPE_API_KEY` | 阿里云 DashScope API Key | — |
| `MODEL_NAME` | 模型名称 | `qwen-max` |
| `LLM_TEMPERATURE` | 温度参数 | `0.0` |
| `FLASK_PORT` | 服务端口 | `5000` |
