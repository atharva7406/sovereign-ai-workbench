"""Unit tests for AuditLogger, automatic API audit recording, and GET /audit/logs."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from fastapi.testclient import TestClient

# Ensure src is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sovereign_workbench.api.main import create_app
from sovereign_workbench.audit import AuditLogger
from sovereign_workbench.auth.jwt_auth import DEMO_USERS
from sovereign_workbench.models.base import ModelAdapter
from sovereign_workbench.models.config import ModelsConfig
from sovereign_workbench.models.types import ChatMessage, ModelResponse, ToolCall
from sovereign_workbench.policy import PolicyEngine


class _ScriptedAuditAdapter(ModelAdapter):
    """Fake ModelAdapter returning scripted responses for audit endpoint tests."""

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


def test_audit_logger_sanitizes_output_and_filters_queries(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "audit.db"
    logger = AuditLogger(db_file)
    try:
        long_arg = "A" * 200
        logger.record_event(
            username="analyst",
            role="analyst",
            endpoint="/agent/run",
            status="ok",
            model_used="qwen3:8b",
            task_type="document",
            steps_taken=2,
            stopped_reason="completed",
            latency_ms=45,
            tool_trace=[
                {
                    "step": 1,
                    "tool_name": "read_file",
                    "arguments": {"path": long_arg},
                    "status": "blocked",
                    "output": "TOP_SECRET_HV_SEC_09_CONTENT",
                }
            ],
        )
        logger.record_event(
            username="admin",
            role="admin",
            endpoint="/chat",
            status="ok",
            model_used="gemma3:latest",
            task_type="general",
            steps_taken=1,
            stopped_reason="completed",
            latency_ms=12,
        )

        all_events = logger.query_events()
        assert len(all_events) == 2
        # Newest first
        assert all_events[0]["username"] == "admin"
        assert all_events[1]["username"] == "analyst"
        assert all_events[1]["status"] == "blocked"
        assert all_events[1]["blocked_actions_count"] == 1
        assert "TOP_SECRET_HV_SEC_09_CONTENT" not in all_events[1]["tool_trace_json"]
        assert len(all_events[1]["tool_trace"][0]["arguments"]["path"]) == 120

        blocked_only = logger.query_events(only_blocked=True)
        assert len(blocked_only) == 1
        assert blocked_only[0]["username"] == "analyst"

        admin_only = logger.query_events(username="admin", role="admin")
        assert len(admin_only) == 1
        assert admin_only[0]["endpoint"] == "/chat"
    finally:
        logger.close()


def test_audit_logger_thread_safety() -> None:
    logger = AuditLogger(":memory:")
    try:
        def _write(idx: int) -> str:
            evt = logger.record_event(
                username=f"user-{idx % 2}",
                role="analyst" if idx % 2 == 0 else "admin",
                endpoint="/chat",
                status="ok",
                model_used="gemma3:latest",
                task_type="general",
                steps_taken=1,
                stopped_reason="completed",
                latency_ms=5,
            )
            return evt.id

        with ThreadPoolExecutor(max_workers=8) as pool:
            ids = list(pool.map(_write, range(32)))

        assert len(set(ids)) == 32
        assert len(logger.query_events(limit=50)) == 32
    finally:
        logger.close()


def test_api_records_audit_events_and_enforces_admin_audit_logs_rbac(tmp_path: Path) -> None:
    config = ModelsConfig.from_file(PROJECT_ROOT / "config" / "models.json")
    policy = PolicyEngine.from_file(PROJECT_ROOT / "config" / "policies.json")
    audit_logger = AuditLogger(tmp_path / "audit.db")

    adapter = _ScriptedAuditAdapter(
        [
            ModelResponse(content="General chat reply.", model="gemma3:latest"),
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
            ModelResponse(content="Blocked from reading restricted file.", model="qwen3:8b"),
        ]
    )

    try:
        app = create_app(
            config=config,
            adapter=adapter,
            workspace_root=PROJECT_ROOT / "workspace",
            policy_engine=policy,
            audit_logger=audit_logger,
        )
        client = TestClient(app)

        analyst_token = client.post(
            "/auth/login",
            json={"username": "analyst", "password": DEMO_USERS["analyst"]["password"]},
        ).json()["access_token"]
        admin_token = client.post(
            "/auth/login",
            json={"username": "admin", "password": DEMO_USERS["admin"]["password"]},
        ).json()["access_token"]

        # Trigger /chat and blocked /agent/run as analyst
        chat_resp = client.post(
            "/chat",
            json={"prompt": "Hello"},
            headers={"Authorization": f"Bearer {analyst_token}"},
        )
        assert chat_resp.status_code == 200

        agent_resp = client.post(
            "/agent/run",
            json={"prompt": "Read security_incident_keys.md"},
            headers={"Authorization": f"Bearer {analyst_token}"},
        )
        assert agent_resp.status_code == 200

        # GET /audit/logs RBAC
        assert client.get("/audit/logs").status_code == 401
        assert (
            client.get(
                "/audit/logs",
                headers={"Authorization": f"Bearer {analyst_token}"},
            ).status_code
            == 403
        )

        logs_resp = client.get(
            "/audit/logs",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert logs_resp.status_code == 200
        logs_body = logs_resp.json()
        assert logs_body["count"] == 2
        assert logs_body["events"][0]["endpoint"] == "/agent/run"
        assert logs_body["events"][0]["status"] == "blocked"
        assert logs_body["events"][0]["blocked_actions_count"] == 1
        assert "HV-SEC-09" not in logs_body["events"][0]["tool_trace_json"]
        assert logs_body["events"][1]["endpoint"] == "/chat"
        assert logs_body["events"][1]["status"] == "ok"

        blocked_resp = client.get(
            "/audit/logs?only_blocked=true",
            headers={"Authorization": f"Bearer {admin_token}"},
        )
        assert blocked_resp.status_code == 200
        blocked_body = blocked_resp.json()
        assert blocked_body["count"] == 1
        assert blocked_body["events"][0]["endpoint"] == "/agent/run"
        assert blocked_body["events"][0]["status"] == "blocked"
    finally:
        audit_logger.close()
