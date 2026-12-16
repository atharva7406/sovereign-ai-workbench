"""Unit tests for DockerCodeSandbox and RBAC-protected run_python execution."""

import subprocess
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
from sovereign_workbench.policy import PolicyEngine
from sovereign_workbench.sandbox import DockerCodeSandbox, SandboxResult
from sovereign_workbench.tools import ToolError


class _ScriptedSandboxAdapter(ModelAdapter):
    """Fake ModelAdapter returning scripted responses for /agent/run RBAC tests."""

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


def test_sandbox_hardened_docker_flags_and_normal_execution() -> None:
    recorded_calls: List[Dict[str, Any]] = []

    def fake_runner(cmd, **kwargs):
        recorded_calls.append({"cmd": cmd, "kwargs": kwargs})
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="42\n",
            stderr="",
        )

    sandbox = DockerCodeSandbox(runner=fake_runner)
    result = sandbox.run("print(6 * 7)")

    assert result == SandboxResult(
        stdout="42\n",
        stderr="",
        exit_code=0,
        timed_out=False,
        truncated=False,
    )
    assert len(recorded_calls) == 1
    cmd = recorded_calls[0]["cmd"]
    assert cmd[:4] == ["docker", "run", "--rm", "-i"]
    assert "--name" in cmd
    assert cmd[cmd.index("--name") + 1].startswith("sovereign-sandbox-")
    assert cmd[cmd.index("--network") + 1] == "none"
    assert "--read-only" in cmd
    assert cmd[cmd.index("--tmpfs") + 1] == "/tmp:rw,noexec,nosuid,size=16m"
    assert cmd[cmd.index("--cap-drop") + 1] == "ALL"
    assert cmd[cmd.index("--security-opt") + 1] == "no-new-privileges"
    assert cmd[cmd.index("--user") + 1] == "65534:65534"
    assert cmd[cmd.index("--memory") + 1] == "256m"
    assert cmd[cmd.index("--cpus") + 1] == "0.5"
    assert cmd[cmd.index("--pids-limit") + 1] == "64"
    assert cmd[-3:] == ["python", "-I", "-"]
    assert recorded_calls[0]["kwargs"]["input"] == "print(6 * 7)"
    assert recorded_calls[0]["kwargs"]["timeout"] == 10


def test_sandbox_timeout_triggers_container_cleanup() -> None:
    recorded_cmds: List[List[str]] = []

    def timeout_runner(cmd, **kwargs):
        recorded_cmds.append(cmd)
        if cmd[:2] == ["docker", "run"]:
            raise subprocess.TimeoutExpired(
                cmd=cmd,
                timeout=10,
                output=b"partial stdout",
                stderr=b"partial stderr",
            )
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="", stderr="")

    sandbox = DockerCodeSandbox(timeout_seconds=10, runner=timeout_runner)
    result = sandbox.run("while True: pass")

    assert result.timed_out is True
    assert result.exit_code == 124
    assert result.stdout == "partial stdout"
    assert result.stderr == "partial stderr"
    assert len(recorded_cmds) == 2

    run_cmd, rm_cmd = recorded_cmds
    container_name = run_cmd[run_cmd.index("--name") + 1]
    assert rm_cmd == ["docker", "rm", "-f", container_name]


def test_sandbox_oversized_code_and_truncated_output() -> None:
    def large_output_runner(cmd, **kwargs):
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="X" * 100,
            stderr="E" * 10,
        )

    sandbox = DockerCodeSandbox(max_code_bytes=20, max_output_chars=50, runner=large_output_runner)

    with pytest.raises(ToolError, match="exceeds max_code_bytes"):
        sandbox.run("x = '12345678901234567890'")

    with pytest.raises(ToolError, match="non-empty string"):
        sandbox.run("   ")

    result = sandbox.run("print('ok')")
    assert result.truncated is True
    assert result.stdout.startswith("X" * 50)
    assert "[truncated]" in result.stdout
    assert result.stderr == "E" * 10


def test_sandbox_missing_docker_binary_raises_tool_error() -> None:
    def missing_runner(cmd, **kwargs):
        raise FileNotFoundError("docker not found")

    sandbox = DockerCodeSandbox(runner=missing_runner)
    with pytest.raises(ToolError, match="Docker CLI is not available"):
        sandbox.run("print(1)")


def test_agent_run_rbac_admin_executes_and_analyst_blocked(tmp_path: Path) -> None:
    config = ModelsConfig.from_file(PROJECT_ROOT / "config" / "models.json")
    policy = PolicyEngine.from_file(PROJECT_ROOT / "config" / "policies.json")

    sandbox_calls: List[str] = []

    def fake_runner(cmd, **kwargs):
        sandbox_calls.append(kwargs["input"])
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="99\n", stderr="")

    sandbox = DockerCodeSandbox(runner=fake_runner)

    # 1. Admin JWT -> run_python executes
    admin_adapter = _ScriptedSandboxAdapter(
        [
            ModelResponse(
                content="",
                model="qwen3:8b",
                tool_calls=[ToolCall(name="run_python", arguments={"code": "print(99)"})],
            ),
            ModelResponse(content="The output is 99.", model="qwen3:8b"),
        ]
    )
    admin_app = create_app(
        config=config,
        adapter=admin_adapter,
        workspace_root=tmp_path,
        policy_engine=policy,
        code_sandbox=sandbox,
    )
    admin_client = TestClient(admin_app)
    admin_token = admin_client.post(
        "/auth/login",
        json={"username": "admin", "password": DEMO_USERS["admin"]["password"]},
    ).json()["access_token"]

    admin_resp = admin_client.post(
        "/agent/run",
        json={"prompt": "Calculate 99 in python"},
        headers={"Authorization": f"Bearer {admin_token}"},
    )
    assert admin_resp.status_code == 200
    admin_body = admin_resp.json()
    assert admin_body["tool_trace"][0]["tool_name"] == "run_python"
    assert admin_body["tool_trace"][0]["status"] == "ok"
    assert "99" in admin_body["tool_trace"][0]["output"]
    assert sandbox_calls == ["print(99)"]

    # 2. Analyst JWT -> run_python is blocked and sandbox runner is NEVER invoked
    sandbox_calls.clear()
    analyst_adapter = _ScriptedSandboxAdapter(
        [
            ModelResponse(
                content="",
                model="qwen3:8b",
                tool_calls=[ToolCall(name="run_python", arguments={"code": "print(99)"})],
            ),
            ModelResponse(content="Blocked by policy.", model="qwen3:8b"),
        ]
    )
    analyst_app = create_app(
        config=config,
        adapter=analyst_adapter,
        workspace_root=tmp_path,
        policy_engine=policy,
        code_sandbox=sandbox,
    )
    analyst_client = TestClient(analyst_app)
    analyst_token = analyst_client.post(
        "/auth/login",
        json={"username": "analyst", "password": DEMO_USERS["analyst"]["password"]},
    ).json()["access_token"]

    analyst_resp = analyst_client.post(
        "/agent/run",
        json={"prompt": "Calculate 99 in python"},
        headers={"Authorization": f"Bearer {analyst_token}"},
    )
    assert analyst_resp.status_code == 200
    analyst_body = analyst_resp.json()
    assert analyst_body["tool_trace"][0]["tool_name"] == "run_python"
    assert analyst_body["tool_trace"][0]["status"] == "blocked"
    assert sandbox_calls == []
