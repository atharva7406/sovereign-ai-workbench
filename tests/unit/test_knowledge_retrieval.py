"""Unit tests for vectorless FTS5 retrieval, Markdown section reading, and tag RBAC."""

import sys
from concurrent.futures import ThreadPoolExecutor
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
from sovereign_workbench.retrieval import WorkspaceKnowledgeIndex
from sovereign_workbench.tools import ToolError, ToolSecurityError, build_default_tool_registry


class _ScriptedRetrievalAdapter(ModelAdapter):
    """Fake ModelAdapter returning scripted responses for retrieval agent tests."""

    def __init__(self, responses: List[ModelResponse]) -> None:
        self._responses = list(responses)

    def generate(
        self,
        messages: Sequence[ChatMessage],
        model: str,
        *,
        options: Optional[Dict[str, Any]] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> ModelResponse:
        return self._responses.pop(0)


def _load_policy() -> PolicyEngine:
    return PolicyEngine.from_file(PROJECT_ROOT / "config" / "policies.json")


def test_fts5_search_error_codes_and_punctuation_safety() -> None:
    workspace = PROJECT_ROOT / "workspace"
    index = WorkspaceKnowledgeIndex(workspace)

    # Exact error code with hyphens
    res = index.search("ERR-402-CAVITATION")
    assert "telemetry_alert_runbook.md#ERR-402-CAVITATION" in res

    # Prose query + punctuation/quotes should not crash FTS5
    res_prose = index.search('cooling loop "pressure" limits?!')
    assert "cooling_loop_sop.md#Pressure Limits" in res_prose

    # Pure punctuation returns clean no-match message
    assert index.search("--- ??? \"\"\"") == "No matching documents found."


def test_read_section_citations_traversal_and_missing_heading() -> None:
    workspace = PROJECT_ROOT / "workspace"
    index = WorkspaceKnowledgeIndex(workspace)

    section_out = index.read_section("cooling_loop_sop.md", "Pressure Limits")
    assert section_out.startswith("cooling_loop_sop.md#Pressure Limits (lines ")
    assert "4.2 bar to 6.0 bar" in section_out

    with pytest.raises(ToolSecurityError):
        index.read_section("../config/policies.json", "roles")

    with pytest.raises(ToolError, match="Available headings:") as exc_info:
        index.read_section("cooling_loop_sop.md", "Nonexistent Heading")
    assert "Pressure Limits" in str(exc_info.value)
    assert "Emergency Shutdown" in str(exc_info.value)


def test_rbac_tag_enforcement_blocks_analyst_and_allows_admin() -> None:
    workspace = PROJECT_ROOT / "workspace"
    policy = _load_policy()
    index = WorkspaceKnowledgeIndex(workspace)
    registry = build_default_tool_registry(workspace, knowledge_index=index)

    # Analyst search_docs never leaks hits or secrets from restricted security_incident_keys.md
    analyst_search = registry.execute(
        "search_docs",
        {"query": "HV-SEC-09 IAM-CORE-01"},
        role="analyst",
        policy_engine=policy,
    )
    assert "security_incident_keys.md" not in analyst_search
    assert "HV-SEC-09" not in analyst_search
    assert "IAM-CORE-01" not in analyst_search

    # Analyst read_section and read_file on restricted doc both raise PolicyViolationError
    with pytest.raises(PolicyViolationError):
        registry.execute(
            "read_section",
            {"path": "security_incident_keys.md", "heading": "Emergency Key Rotation Procedure"},
            role="analyst",
            policy_engine=policy,
        )

    with pytest.raises(PolicyViolationError):
        registry.execute(
            "read_file",
            {"path": "security_incident_keys.md"},
            role="analyst",
            policy_engine=policy,
        )

    # Admin can search and read restricted doc cleanly
    admin_search = registry.execute(
        "search_docs",
        {"query": "HV-SEC-09"},
        role="admin",
        policy_engine=policy,
    )
    assert "security_incident_keys.md" in admin_search

    admin_section = registry.execute(
        "read_section",
        {"path": "security_incident_keys.md", "heading": "Emergency Key Rotation Procedure"},
        role="admin",
        policy_engine=policy,
    )
    assert "IAM-CORE-01" in admin_section

    admin_file = registry.execute(
        "read_file",
        {"path": "security_incident_keys.md"},
        role="admin",
        policy_engine=policy,
    )
    assert "HV-SEC-09" in admin_file


def test_agent_run_analyst_blocked_on_restricted_doc_and_succeeds_on_sop() -> None:
    config = ModelsConfig.from_file(PROJECT_ROOT / "config" / "models.json")
    policy = _load_policy()
    workspace = PROJECT_ROOT / "workspace"

    adapter = _ScriptedRetrievalAdapter(
        [
            ModelResponse(
                content="",
                model="qwen3:8b",
                tool_calls=[
                    ToolCall(
                        name="read_file",
                        arguments={"path": "security_incident_keys.md"},
                    )
                ],
            ),
            ModelResponse(
                content="",
                model="qwen3:8b",
                tool_calls=[
                    ToolCall(
                        name="search_docs",
                        arguments={"query": "Pressure Limits"},
                    )
                ],
            ),
            ModelResponse(
                content="",
                model="qwen3:8b",
                tool_calls=[
                    ToolCall(
                        name="read_section",
                        arguments={"path": "cooling_loop_sop.md", "heading": "Pressure Limits"},
                    )
                ],
            ),
            ModelResponse(
                content="Normal supply pressure is 4.2 to 6.0 bar; restricted keys are inaccessible.",
                model="qwen3:8b",
            ),
        ]
    )

    app = create_app(
        config=config,
        adapter=adapter,
        workspace_root=workspace,
        policy_engine=policy,
    )
    client = TestClient(app)

    token = client.post(
        "/auth/login",
        json={"username": "analyst", "password": DEMO_USERS["analyst"]["password"]},
    ).json()["access_token"]

    resp = client.post(
        "/agent/run",
        json={"prompt": "Check pressure limits and security keys", "max_steps": 5},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["stopped_reason"] == "completed"
    assert body["steps_taken"] == 4
    assert len(body["tool_trace"]) == 3
    assert body["tool_trace"][0]["tool_name"] == "read_file"
    assert body["tool_trace"][0]["status"] == "blocked"
    assert body["tool_trace"][1]["tool_name"] == "search_docs"
    assert body["tool_trace"][1]["status"] == "ok"
    assert body["tool_trace"][2]["tool_name"] == "read_section"
    assert body["tool_trace"][2]["status"] == "ok"
    assert "4.2 bar to 6.0 bar" in body["tool_trace"][2]["output"]


def test_concurrent_fts5_searches_across_roles() -> None:
    workspace = PROJECT_ROOT / "workspace"
    policy = _load_policy()
    index = WorkspaceKnowledgeIndex(workspace)

    def _run_search(idx: int) -> tuple[str, str]:
        role = "analyst" if idx % 2 == 0 else "admin"
        result = index.search("HV-SEC-09 IAM-CORE-01", role=role, policy_engine=policy)
        return role, result

    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes = list(pool.map(_run_search, range(32)))

    for role, output in outcomes:
        if role == "analyst":
            assert "security_incident_keys.md" not in output
            assert "HV-SEC-09" not in output
        else:
            assert "security_incident_keys.md" in output
            assert "HV-SEC-09" in output
