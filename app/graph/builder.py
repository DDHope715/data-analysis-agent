from __future__ import annotations
from langchain_core.messages import ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from app.graph.state import GraphState
from app.graph.tools import TOOLS
from app.graph.nodes import agent_node, fallback_node
from app.logger import get_logger

_log = get_logger(__name__)

_raw_tool_node = ToolNode(TOOLS)


def _tool_node_with_error_capture(state: GraphState) -> dict:
    """包装 ToolNode，捕获工具执行错误并写入 state['tool_error']。"""
    result = _raw_tool_node.invoke(state)
    new_messages = result.get("messages", [])
    for msg in new_messages:
        if isinstance(msg, ToolMessage) and getattr(msg, "status", None) == "error":
            _log.warning(f"Tool error detected in ToolMessage: {msg.content[:200]}")
            return {**result, "tool_error": msg.content}
    return result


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
    graph.add_node("tool_node", _tool_node_with_error_capture)
    graph.add_node("fallback_node", fallback_node)

    graph.add_edge(START, "agent_node")
    graph.add_conditional_edges(
        "agent_node", should_continue,
        {"tool_node": "tool_node", END: END}
    )
    graph.add_conditional_edges(
        "tool_node", handle_tool_result,
        {"agent_node": "agent_node", "fallback_node": "fallback_node"}
    )
    graph.add_edge("fallback_node", END)

    compiled = graph.compile()
    _log.info("StateGraph compiled successfully")
    return compiled
