from __future__ import annotations
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from app.config import settings
from app.graph.state import GraphState
from app.graph.tools import TOOLS
from app.logger import get_logger

_log = get_logger(__name__)

_llm = None


def _get_llm():
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(
            model=settings.model_name,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            openai_api_key=settings.dashscope_api_key or "placeholder",
            openai_api_base=settings.dashscope_base_url,
        ).bind_tools(TOOLS)
    return _llm


def agent_node(state: GraphState) -> dict:
    messages = state["messages"]
    _log.debug(f"agent_node: {len(messages)} messages in state")
    try:
        response = _get_llm().invoke(messages)
        tool_names = [tc["name"] for tc in (response.tool_calls or [])]
        _log.info(f"LLM response: tool_calls={tool_names}")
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
