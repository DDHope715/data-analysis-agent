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
                    content=(
                        f"请对数据集 '{dataset}' 进行完整分析：先清洗数据（strategy=mean），"
                        f"再提取特征，最后用 threshold={threshold} 检测异常点，给出结论。"
                    )
                )],
                "dataset": dataset,
                "threshold": threshold,
                "tool_error": None,
                "steps": [],
            }
            seen_step_count = 0
            try:
                for event in _graph.stream(initial_state, config={"recursion_limit": 10}):
                    for _node_name, node_state in event.items():
                        current_steps = node_state.get("steps", [])
                        new_steps = current_steps[seen_step_count:]
                        for step in new_steps:
                            _log.debug(f"SSE step: {step}")
                            yield (
                                f"data: {json.dumps({'type': 'step', 'content': step}, ensure_ascii=False)}\n\n"
                            )
                        seen_step_count = len(current_steps)

                        messages = node_state.get("messages", [])
                        if messages:
                            last = messages[-1]
                            if (
                                isinstance(last, AIMessage)
                                and last.content
                                and not getattr(last, "tool_calls", None)
                            ):
                                yield (
                                    f"data: {json.dumps({'type': 'result', 'content': last.content}, ensure_ascii=False)}\n\n"
                                )

                yield f"data: {json.dumps({'type': 'done'})}\n\n"
            except Exception as e:
                _log.error(f"graph stream error: {e}")
                yield (
                    f"data: {json.dumps({'type': 'error', 'content': str(e)}, ensure_ascii=False)}\n\n"
                )
                yield f"data: {json.dumps({'type': 'done'})}\n\n"

        return Response(
            event_stream(),
            mimetype="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=settings.flask_port, debug=settings.flask_debug)
