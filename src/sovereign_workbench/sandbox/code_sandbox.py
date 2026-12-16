"""Ephemeral, hardened Docker-based Python code execution sandbox."""

from __future__ import annotations

import subprocess
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

from sovereign_workbench.tools.file_tools import ToolError


@dataclass(frozen=True)
class SandboxResult:
    """Structured result from an isolated sandbox execution."""

    stdout: str
    stderr: str
    exit_code: int
    timed_out: bool
    truncated: bool


def _coerce_output(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


class DockerCodeSandbox:
    """Runs untrusted Python snippets inside ephemeral --network none containers."""

    def __init__(
        self,
        image: str = "python:3.12-slim",
        timeout_seconds: int = 10,
        memory_limit: str = "256m",
        cpu_limit: str = "0.5",
        pids_limit: int = 64,
        max_code_bytes: int = 16_000,
        max_output_chars: int = 8_000,
        runner: Callable[..., Any] = subprocess.run,
    ) -> None:
        self.image = image
        self.timeout_seconds = timeout_seconds
        self.memory_limit = memory_limit
        self.cpu_limit = cpu_limit
        self.pids_limit = pids_limit
        self.max_code_bytes = max_code_bytes
        self.max_output_chars = max_output_chars
        self._runner = runner

    def _truncate(self, text: str) -> Tuple[str, bool]:
        if len(text) <= self.max_output_chars:
            return text, False
        return text[: self.max_output_chars] + "\n... [truncated]", True

    def run(self, code: str) -> SandboxResult:
        """Execute Python code in an ephemeral hardened Docker container."""
        if not isinstance(code, str) or not code.strip():
            raise ToolError("Code must be a non-empty string.")

        code_bytes = code.encode("utf-8")
        if len(code_bytes) > self.max_code_bytes:
            raise ToolError(
                f"Code size ({len(code_bytes)} bytes) exceeds max_code_bytes ({self.max_code_bytes})."
            )

        container_name = f"sovereign-sandbox-{uuid.uuid4().hex[:12]}"
        cmd = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--name",
            container_name,
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/tmp:rw,noexec,nosuid,size=16m",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--user",
            "65534:65534",
            "--memory",
            self.memory_limit,
            "--cpus",
            self.cpu_limit,
            "--pids-limit",
            str(self.pids_limit),
            self.image,
            "python",
            "-I",
            "-",
        ]

        try:
            completed = self._runner(
                cmd,
                input=code,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except FileNotFoundError as exc:
            raise ToolError("Docker CLI is not available for sandbox execution.") from exc
        except subprocess.TimeoutExpired as exc:
            try:
                self._runner(
                    ["docker", "rm", "-f", container_name],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
            except Exception:
                pass
            stdout, out_trunc = self._truncate(_coerce_output(exc.stdout))
            stderr, err_trunc = self._truncate(_coerce_output(exc.stderr))
            return SandboxResult(
                stdout=stdout,
                stderr=stderr,
                exit_code=124,
                timed_out=True,
                truncated=out_trunc or err_trunc,
            )

        stdout, out_trunc = self._truncate(_coerce_output(completed.stdout))
        stderr, err_trunc = self._truncate(_coerce_output(completed.stderr))
        return SandboxResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=int(completed.returncode),
            timed_out=False,
            truncated=out_trunc or err_trunc,
        )

    def execute_as_tool(self, code: str) -> str:
        """Run code and return a formatted summary suitable for an LLM tool response."""
        result = self.run(code)
        parts = [
            f"exit_code: {result.exit_code}",
            f"timed_out: {result.timed_out}",
        ]
        if result.truncated:
            parts.append("truncated: True")
        if result.stdout:
            parts.append(f"stdout:\n{result.stdout}")
        if result.stderr:
            parts.append(f"stderr:\n{result.stderr}")
        return "\n".join(parts)
