"""Role-based policy engine for tool authorization and agent step limits."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Sequence

from sovereign_workbench.tools.file_tools import ToolSecurityError


class PolicyViolationError(ToolSecurityError):
    """Raised when a role attempts an action disallowed by policy."""


@dataclass(frozen=True)
class RolePolicy:
    """Normalized permissions and execution limits for a single role."""

    allowed_tools: FrozenSet[str]
    max_agent_steps: int


class PolicyEngine:
    """Deny-by-default role-based policy engine."""

    def __init__(self, policies: Dict[str, Any]) -> None:
        raw_default = policies.get("default_policy", {})
        self._default_policy = self._parse_role_policy(
            raw_default,
            fallback_tools=frozenset(),
            fallback_steps=1,
        )

        raw_roles = policies.get("roles", {}) if "roles" in policies else {
            k: v for k, v in policies.items() if k != "default_policy"
        }
        self._roles: Dict[str, RolePolicy] = {
            role_name: self._parse_role_policy(
                role_cfg,
                fallback_tools=self._default_policy.allowed_tools,
                fallback_steps=self._default_policy.max_agent_steps,
            )
            for role_name, role_cfg in raw_roles.items()
            if isinstance(role_cfg, dict)
        }

    @staticmethod
    def _parse_role_policy(
        cfg: Dict[str, Any],
        *,
        fallback_tools: FrozenSet[str],
        fallback_steps: int,
    ) -> RolePolicy:
        raw_tools = cfg.get("allowed_tools")
        allowed_tools = (
            frozenset(str(t) for t in raw_tools)
            if isinstance(raw_tools, list)
            else fallback_tools
        )
        raw_steps = cfg.get("max_agent_steps", fallback_steps)
        max_steps = max(1, int(raw_steps))
        return RolePolicy(allowed_tools=allowed_tools, max_agent_steps=max_steps)

    @classmethod
    def from_file(cls, path: str | Path) -> PolicyEngine:
        """Load policy configuration from a JSON file."""
        filepath = Path(path)
        if not filepath.is_file():
            raise FileNotFoundError(f"Policy configuration file not found at: {filepath}")
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("Policy configuration must be a JSON object.")
        return cls(data)

    def _get_policy(self, role: str) -> RolePolicy:
        return self._roles.get(role, self._default_policy)

    def authorize_tool(self, role: str, tool_name: str) -> None:
        """Raise PolicyViolationError if role is not permitted to invoke tool_name."""
        policy = self._get_policy(role)
        if tool_name not in policy.allowed_tools:
            raise PolicyViolationError(
                f"Role '{role}' is not authorized to use tool '{tool_name}'."
            )

    def filter_schemas_for_role(
        self, role: str, schemas: Sequence[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Return only the Ollama tool schemas permitted for role."""
        allowed = self._get_policy(role).allowed_tools
        return [
            schema
            for schema in schemas
            if schema.get("function", {}).get("name") in allowed
        ]

    def clamp_max_steps(self, role: str, requested_steps: int) -> int:
        """Cap requested_steps to the role's configured max_agent_steps."""
        role_max = self._get_policy(role).max_agent_steps
        return max(1, min(requested_steps, role_max))
