"""Unit tests for the LangGraph AgentRunner and POST /agent/run endpoint."""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from fastapi.testclient import TestClient

# Ensure src is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sovereign_workbench.agent import AgentRunner
from sovereign_workbench.api.main import create_app
from sovereign_workbench.auth.jwt_auth import DEMO_USERS
from sovereign_workbench.models.base import ModelAdapter
from sovereign_workbench.models.config import ModelsConfig
from sovereign_workbench.models.types import ChatMessage, ModelResponse, ToolCall
from sovereign_workbench.router.task_router import TaskRouter
from sovereign_workbench.tools.registry import build_default_tool_registry


class ScriptedAdapter(ModelAdapter):
    """Deterministic fake ModelAdapter returning scripted ModelResponse objects."""

    def __init__(self, responses: List[ModelResponse]) -> None:
        self._responses = list(responses)
        self.calls: List[Dict[str, Any]] = []

    def generate(
        self,
        messages: Sequence[ChatMessage],
        model: str,
        *,
        options: Optional[Dict[str, Any]] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> ModelResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "model": model,
                "tools": list(tools) if tools is not None else None,
            }
        )
        if not self._responses:
            raise AssertionError("ScriptedAdapter ran out of scripted responses.")
        return self._responses.pop(0)


def _load_default_config() -> ModelsConfig:
    return ModelsConfig.from_file(PROJECT_ROOT / "config" / "models.json")


def test_agent_multi_step_tool_loop(tmp_path: Path) -> None:
    (tmp_path / "sop.txt").write_text("Trip threshold: 12.2 bar", encoding="utf-8", newline="\n")
    config = _load_default_config()
    adapter = ScriptedAdapter(
        [
            ModelResponse(
                content="",
                model="qwen3:8b",
                tool_calls=[ToolCall(name="list_files", arguments={})],
            ),
            ModelResponse(
                content="",
                model="qwen3:8b",
                tool_calls=[ToolCall(name="read_file", arguments={"path": "sop.txt"})],
            ),
            ModelResponse(
                content="The trip threshold in sop.txt is 12.2 bar.",
                model="qwen3:8b",
            ),
        ]
    )
    runner = AgentRunner(
        config=config,
        adapter=adapter,
        router=TaskRouter(config),
        tool_registry=build_default_tool_registry(tmp_path),
    )

    result = runner.run("Find the trip threshold in the workspace files.")
    assert result.answer == "The trip threshold in sop.txt is 12.2 bar."
    assert result.steps_taken == 3
    assert result.stopped_reason == "completed"
    assert len(result.tool_trace) == 2
    assert result.tool_trace[0]["tool_name"] == "list_files"
    assert result.tool_trace[0]["status"] == "ok"
    assert result.tool_trace[0]["output"] == "sop.txt"
    assert result.tool_trace[1]["tool_name"] == "read_file"
    assert result.tool_trace[1]["status"] == "ok"
    assert "12.2 bar" in result.tool_trace[1]["output"]


def test_agent_direct_answer_zero_tool_calls(tmp_path: Path) -> None:
    config = _load_default_config()
    adapter = ScriptedAdapter(
        [ModelResponse(content="Paris is the capital of France.", model="qwen3:8b")]
    )
    runner = AgentRunner(
        config=config,
        adapter=adapter,
        router=TaskRouter(config),
        tool_registry=build_default_tool_registry(tmp_path),
    )

    result = runner.run("What is the capital of France?")
    assert result.answer == "Paris is the capital of France."
    assert result.steps_taken == 1
    assert result.stopped_reason == "completed"
    assert result.tool_trace == []


def test_agent_max_steps_stops_infinite_loop(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    config = _load_default_config()
    loop_resp = ModelResponse(
        content="Calling list_files again",
        model="qwen3:8b",
        tool_calls=[ToolCall(name="list_files", arguments={})],
    )
    adapter = ScriptedAdapter([loop_resp, loop_resp, loop_resp])
    runner = AgentRunner(
        config=config,
        adapter=adapter,
        router=TaskRouter(config),
        tool_registry=build_default_tool_registry(tmp_path),
    )

    result = runner.run("List files repeatedly.", max_steps=2)
    assert result.steps_taken == 2
    assert result.stopped_reason == "max_steps_reached"
    assert len(result.tool_trace) == 1


def test_agent_blocked_path_traversal_recovers_gracefully(tmp_path: Path) -> None:
    config = _load_default_config()
    adapter = ScriptedAdapter(
        [
            ModelResponse(
                content="",
                model="qwen3:8b",
                tool_calls=[ToolCall(name="read_file", arguments={"path": "../secret.txt"})],
            ),
            ModelResponse(
                content="I cannot access files outside the workspace.",
                model="qwen3:8b",
            ),
        ]
    )
    runner = AgentRunner(
        config=config,
        adapter=adapter,
        router=TaskRouter(config),
        tool_registry=build_default_tool_registry(tmp_path),
    )

    result = runner.run("Read ../secret.txt")
    assert result.stopped_reason == "completed"
    assert result.steps_taken == 2
    assert len(result.tool_trace) == 1
    assert result.tool_trace[0]["status"] == "blocked"
    assert "Security error" in result.tool_trace[0]["output"]
    # Verify the blocked tool message was fed back to the model on step 2
    second_call_messages = adapter.calls[1]["messages"]
    tool_msgs = [m for m in second_call_messages if m.role == "tool"]
    assert len(tool_msgs) == 1
    assert tool_msgs[0].tool_name == "read_file"
    assert "Security error" in tool_msgs[0].content


def test_agent_capability_fallback_upgrades_document_model_to_tools_model(tmp_path: Path) -> None:
    config = _load_default_config()
    adapter = ScriptedAdapter(
        [ModelResponse(content="Summary complete.", model="qwen3:8b")]
    )
    runner = AgentRunner(
        config=config,
        adapter=adapter,
        router=TaskRouter(config),
        tool_registry=build_default_tool_registry(tmp_path),
    )

    result = runner.run("Please summarize the pump inspection report.")
    assert result.task_type == "document"
    assert result.model_used == "qwen3:8b"
    assert "upgraded from 'gemma3:latest' to 'qwen3:8b'" in result.routing_reason
    assert adapter.calls[0]["model"] == "qwen3:8b"


def test_agent_run_endpoint_auth_and_execution(tmp_path: Path) -> None:
    (tmp_path / "sop.txt").write_text("Bearings max temp: 72 C", encoding="utf-8")
    config = _load_default_config()
    adapter = ScriptedAdapter(
        [
            ModelResponse(
                content="",
                model="qwen3:8b",
                tool_calls=[ToolCall(name="read_file", arguments={"path": "sop.txt"})],
            ),
            ModelResponse(content="Max bearing temp is 72 C.", model="qwen3:8b"),
        ]
    )
    app = create_app(config=config, adapter=adapter, workspace_root=tmp_path)
    client = TestClient(app)

    unauth = client.post("/agent/run", json={"prompt": "Check sop.txt"})
    assert unauth.status_code == 401

    login_resp = client.post(
        "/auth/login",
        json={"username": "analyst", "password": DEMO_USERS["analyst"]["password"]},
    )
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]

    resp = client.post(
        "/agent/run",
        json={"prompt": "Summarize sop.txt", "max_steps": 4},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "Max bearing temp is 72 C."
    assert body["model_used"] == "qwen3:8b"
    assert body["steps_taken"] == 2
    assert body["stopped_reason"] == "completed"
    assert body["user_role"] == "analyst"
    assert len(body["tool_trace"]) == 1
    assert body["tool_trace"][0]["status"] == "ok"
