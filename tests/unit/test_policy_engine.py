"""Unit tests for PolicyEngine, ToolRegistry policy enforcement, and /agent/run."""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest
from fastapi.testclient import TestClient

# Ensure src is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sovereign_workbench.api.main import create_app
from sovereign_workbench.auth.jwt_auth import DEMO_USERS
from sovereign_workbench.models.base import ModelAdapter
from sovereign_workbench.models.config import ModelsConfig
from sovereign_workbench.models.types import ChatMessage, ModelResponse, ToolCall
from sovereign_workbench.policy import PolicyEngine, PolicyViolationError
from sovereign_workbench.tools import ToolRegistry, build_default_tool_registry


class _ScriptedPolicyAdapter(ModelAdapter):
    """Fake ModelAdapter recording offered tool schemas and returning scripted responses."""

    def __init__(self, responses: List[ModelResponse]) -> None:
        self._responses = list(responses)
        self.offered_tools: List[Optional[List[str]]] = []

    def generate(
        self,
        messages: Sequence[ChatMessage],
        model: str,
        *,
        options: Optional[Dict[str, Any]] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> ModelResponse:
        if tools is None:
            self.offered_tools.append(None)
        else:
            self.offered_tools.append([t["function"]["name"] for t in tools])
        return self._responses.pop(0)


def _load_policy_engine() -> PolicyEngine:
    return PolicyEngine.from_file(PROJECT_ROOT / "config" / "policies.json")


def _build_registry_with_python(tmp_path: Path, python_spy: List[str]) -> ToolRegistry:
    registry = build_default_tool_registry(tmp_path)
    registry.register(
        name="run_python",
        description="Execute Python code in sandbox.",
        parameters={"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
        func=lambda code: python_spy.append(code) or "executed",
    )
    return registry


def test_analyst_permissions_and_schema_filtering(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("hello", encoding="utf-8")
    policy = _load_policy_engine()
    spy: List[str] = []
    registry = _build_registry_with_python(tmp_path, spy)

    # Allowed tools execute cleanly
    assert registry.execute("list_files", {}, role="analyst", policy_engine=policy) == "note.txt"
    assert registry.execute("read_file", {"path": "note.txt"}, role="analyst", policy_engine=policy) == "hello"

    # Forbidden tool is blocked with PolicyViolationError and never executes
    with pytest.raises(PolicyViolationError):
        registry.execute("run_python", {"code": "print(1)"}, role="analyst", policy_engine=policy)
    assert spy == []

    # Schema filtering hides run_python from analyst
    visible = policy.filter_schemas_for_role("analyst", registry.get_ollama_schemas())
    assert [s["function"]["name"] for s in visible] == ["list_files", "read_file"]
    assert policy.clamp_max_steps("analyst", 10) == 5


def test_admin_permissions_and_higher_step_limit(tmp_path: Path) -> None:
    policy = _load_policy_engine()
    spy: List[str] = []
    registry = _build_registry_with_python(tmp_path, spy)

    out = registry.execute("run_python", {"code": "1 + 1"}, role="admin", policy_engine=policy)
    assert out == "executed"
    assert spy == ["1 + 1"]

    visible = policy.filter_schemas_for_role("admin", registry.get_ollama_schemas())
    assert [s["function"]["name"] for s in visible] == ["list_files", "read_file", "run_python"]
    assert policy.clamp_max_steps("admin", 10) == 8


def test_unknown_role_is_denied_by_default(tmp_path: Path) -> None:
    policy = _load_policy_engine()
    registry = build_default_tool_registry(tmp_path)

    with pytest.raises(PolicyViolationError):
        policy.authorize_tool("guest", "list_files")

    with pytest.raises(PolicyViolationError):
        registry.execute("list_files", {}, role="guest", policy_engine=policy)

    assert policy.filter_schemas_for_role("guest", registry.get_ollama_schemas()) == []
    assert policy.clamp_max_steps("guest", 5) == 1


def test_agent_run_endpoint_blocks_forbidden_tool_for_analyst(tmp_path: Path) -> None:
    config = ModelsConfig.from_file(PROJECT_ROOT / "config" / "models.json")
    policy = _load_policy_engine()
    adapter = _ScriptedPolicyAdapter(
        [
            ModelResponse(
                content="",
                model="qwen3:8b",
                tool_calls=[ToolCall(name="run_python", arguments={"code": "print(42)"})],
            ),
            ModelResponse(
                content="I am not authorized to run Python code.",
                model="qwen3:8b",
            ),
        ]
    )
    app = create_app(
        config=config,
        adapter=adapter,
        workspace_root=tmp_path,
        policy_engine=policy,
    )
    client = TestClient(app)

    login_resp = client.post(
        "/auth/login",
        json={"username": "analyst", "password": DEMO_USERS["analyst"]["password"]},
    )
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]

    resp = client.post(
        "/agent/run",
        json={"prompt": "Run python print(42)", "max_steps": 5},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["user_role"] == "analyst"
    assert body["stopped_reason"] == "completed"
    assert len(body["tool_trace"]) == 1
    assert body["tool_trace"][0]["tool_name"] == "run_python"
    assert body["tool_trace"][0]["status"] == "blocked"
    assert "not authorized" in body["tool_trace"][0]["output"]
    # Analyst only saw analyst-permitted tools in offered tool schemas (never run_python)
    assert adapter.offered_tools[0] == ["list_files", "read_file", "search_docs", "read_section"]
    assert "run_python" not in adapter.offered_tools[0]
