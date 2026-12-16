"""Thread-safe SQLite audit logger for Sovereign AI Workbench."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_MAX_ARG_VALUE_CHARS = 120


@dataclass(frozen=True)
class AuditEvent:
    """Structured audit record stored in SQLite."""

    id: str
    timestamp_utc: str
    username: str
    role: str
    endpoint: str
    status: str
    model_used: str
    task_type: str
    steps_taken: int
    stopped_reason: str
    tool_calls_count: int
    blocked_actions_count: int
    latency_ms: int
    tool_trace_json: str


def _truncate_arg_value(value: Any, limit: int = _MAX_ARG_VALUE_CHARS) -> str:
    text = str(value)
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def sanitize_tool_trace(
    tool_trace: Optional[Sequence[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """Strip raw tool outputs and truncate argument values before audit persistence."""
    if not tool_trace:
        return []

    sanitized: List[Dict[str, Any]] = []
    for entry in tool_trace:
        if not isinstance(entry, dict):
            continue
        raw_args = entry.get("arguments")
        safe_args: Dict[str, str] = {}
        if isinstance(raw_args, dict):
            safe_args = {
                str(k): _truncate_arg_value(v) for k, v in raw_args.items()
            }
        sanitized.append(
            {
                "step": entry.get("step"),
                "tool_name": str(entry.get("tool_name", "")),
                "status": str(entry.get("status", "")),
                "arguments": safe_args,
            }
        )
    return sanitized


class AuditLogger:
    """Thread-safe SQLite audit logger supporting file-backed WAL and :memory: DBs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            if self.db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    id TEXT PRIMARY KEY,
                    timestamp_utc TEXT NOT NULL,
                    username TEXT NOT NULL,
                    role TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    status TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    steps_taken INTEGER NOT NULL,
                    stopped_reason TEXT NOT NULL,
                    tool_calls_count INTEGER NOT NULL,
                    blocked_actions_count INTEGER NOT NULL,
                    latency_ms INTEGER NOT NULL,
                    tool_trace_json TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def record_event(
        self,
        *,
        username: str,
        role: str,
        endpoint: str,
        status: str = "ok",
        model_used: str = "",
        task_type: str = "",
        steps_taken: int = 0,
        stopped_reason: str = "",
        tool_trace: Optional[Sequence[Dict[str, Any]]] = None,
        latency_ms: int = 0,
    ) -> AuditEvent:
        """Persist a sanitized audit event and return the created AuditEvent."""
        sanitized_trace = sanitize_tool_trace(tool_trace)
        tool_calls_count = len(sanitized_trace)
        blocked_actions_count = sum(
            1 for item in sanitized_trace if item.get("status") == "blocked"
        )
        effective_status = (
            "blocked"
            if status != "error" and blocked_actions_count > 0
            else status
        )

        event = AuditEvent(
            id=str(uuid.uuid4()),
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            username=username,
            role=role,
            endpoint=endpoint,
            status=effective_status,
            model_used=model_used,
            task_type=task_type,
            steps_taken=int(steps_taken),
            stopped_reason=stopped_reason,
            tool_calls_count=tool_calls_count,
            blocked_actions_count=blocked_actions_count,
            latency_ms=max(0, int(latency_ms)),
            tool_trace_json=json.dumps(sanitized_trace),
        )

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO audit_events (
                    id, timestamp_utc, username, role, endpoint, status,
                    model_used, task_type, steps_taken, stopped_reason,
                    tool_calls_count, blocked_actions_count, latency_ms, tool_trace_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.id,
                    event.timestamp_utc,
                    event.username,
                    event.role,
                    event.endpoint,
                    event.status,
                    event.model_used,
                    event.task_type,
                    event.steps_taken,
                    event.stopped_reason,
                    event.tool_calls_count,
                    event.blocked_actions_count,
                    event.latency_ms,
                    event.tool_trace_json,
                ),
            )
            self._conn.commit()

        return event

    def query_events(
        self,
        *,
        limit: int = 50,
        username: Optional[str] = None,
        role: Optional[str] = None,
        only_blocked: bool = False,
    ) -> List[Dict[str, Any]]:
        """Query audit events newest-first using parameterized SQL."""
        effective_limit = max(1, min(int(limit), 200))
        conditions: List[str] = []
        params: List[Any] = []

        if username is not None and username.strip():
            conditions.append("username = ?")
            params.append(username.strip())
        if role is not None and role.strip():
            conditions.append("role = ?")
            params.append(role.strip())
        if only_blocked:
            conditions.append("(status = 'blocked' OR blocked_actions_count > 0)")

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        sql = f"""
            SELECT
                id, timestamp_utc, username, role, endpoint, status,
                model_used, task_type, steps_taken, stopped_reason,
                tool_calls_count, blocked_actions_count, latency_ms, tool_trace_json
            FROM audit_events
            {where_clause}
            ORDER BY timestamp_utc DESC, rowid DESC
            LIMIT ?
        """
        params.append(effective_limit)

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()

        events: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["tool_trace"] = json.loads(item["tool_trace_json"])
            events.append(item)
        return events

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            self._conn.close()
