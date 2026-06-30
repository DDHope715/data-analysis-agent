import json
import pytest
from unittest.mock import patch, MagicMock
from langchain_core.messages import AIMessage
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

    step_state = MagicMock()
    step_state.get.side_effect = lambda k, d=None: (
        ["LLM 决定调用 clean_data"] if k == "steps" else
        [] if k == "messages" else d
    )

    done_msg = AIMessage(content="分析完成，未发现异常。")
    done_msg.tool_calls = []
    done_state = MagicMock()
    done_state.get.side_effect = lambda k, d=None: (
        ["LLM 决定调用 clean_data", "LLM 推理完成，生成最终结论"] if k == "steps" else
        [done_msg] if k == "messages" else d
    )

    mock_graph.stream.return_value = iter([
        {"agent_node": step_state},
        {"agent_node": done_state},
    ])

    with patch("app.server._graph", mock_graph):
        resp = client.post("/analyze", json={"dataset": "iris", "threshold": 2.5})
        assert resp.status_code == 200
        assert "text/event-stream" in resp.content_type
        raw = resp.data.decode()
        events = [
            json.loads(line[5:].strip())
            for line in raw.splitlines()
            if line.startswith("data:")
        ]
        types = [e["type"] for e in events]
        assert "done" in types


def test_analyze_sse_error_event(client):
    mock_graph = MagicMock()
    mock_graph.stream.side_effect = Exception("graph exploded")

    with patch("app.server._graph", mock_graph):
        resp = client.post("/analyze", json={"dataset": "iris", "threshold": 2.5})
        assert resp.status_code == 200
        raw = resp.data.decode()
        events = [
            json.loads(line[5:].strip())
            for line in raw.splitlines()
            if line.startswith("data:")
        ]
        types = [e["type"] for e in events]
        assert "error" in types
