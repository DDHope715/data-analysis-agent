from unittest.mock import MagicMock, patch
from langchain_core.messages import AIMessage, HumanMessage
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
    tool_call = {"id": "call_1", "name": "clean_data", "args": {}}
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
    """mock LLM 依次调用两个 Tool，最终输出结论，不消耗真实 API。"""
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
        AIMessage(content="分析完成，未发现明显异常。"),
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
    final_messages = events[-1].get("agent_node", {}).get("messages", [])
    assert any("分析完成" in getattr(m, "content", "") for m in final_messages)
