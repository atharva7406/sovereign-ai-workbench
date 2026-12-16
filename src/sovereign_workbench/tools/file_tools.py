"""Security-hardened local workspace file tools."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, List, Optional

if TYPE_CHECKING:
    from sovereign_workbench.policy.policy_engine import PolicyEngine


class ToolError(Exception):
    """Base exception for tool execution failures."""


class ToolSecurityError(ToolError):
    """Raised when a tool call violates workspace sandboxing or path security."""


def _resolve_safe_path(workspace_root: Path, relative_path: str) -> Path:
    """Resolve a relative path strictly within workspace_root."""
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ToolSecurityError("Path must be a non-empty relative string.")
    if "\x00" in relative_path:
        raise ToolSecurityError("Path contains a null byte.")

    candidate = Path(relative_path)
    if (
        candidate.is_absolute()
        or candidate.drive
        or candidate.root
        or relative_path.startswith(("/", "\\"))
    ):
        raise ToolSecurityError(f"Absolute or rooted paths are not allowed: '{relative_path}'")

    workspace_resolved = workspace_root.resolve()
    target_resolved = (workspace_resolved / candidate).resolve()
    if not target_resolved.is_relative_to(workspace_resolved):
        raise ToolSecurityError(f"Path escapes workspace root: '{relative_path}'")

    return target_resolved


class WorkspaceFileTools:
    """Sandboxed file inspection tools scoped to a single workspace directory."""

    def __init__(self, workspace_root: Path, max_read_bytes: int = 50_000) -> None:
        self.workspace_root = Path(workspace_root)
        self.max_read_bytes = max_read_bytes

    def list_files(self, subdir: str = ".") -> str:
        """List non-hidden files and directories inside a workspace subdirectory."""
        target_dir = _resolve_safe_path(self.workspace_root, subdir)
        if not target_dir.is_dir():
            raise ToolError(f"Directory not found: '{subdir}'")

        workspace_resolved = self.workspace_root.resolve()
        entries: List[str] = []
        for entry in sorted(target_dir.iterdir(), key=lambda p: p.name):
            if entry.name.startswith("."):
                continue
            rel = entry.relative_to(workspace_resolved).as_posix()
            if entry.is_dir():
                rel += "/"
            entries.append(rel)

        return "\n".join(entries)

    def read_file(
        self,
        path: str,
        *,
        role: Optional[str] = None,
        policy_engine: Optional[PolicyEngine] = None,
    ) -> str:
        """Read a UTF-8 text file inside the workspace up to max_read_bytes."""
        target_file = _resolve_safe_path(self.workspace_root, path)
        if not target_file.is_file():
            raise ToolError(f"File not found: '{path}'")

        size = target_file.stat().st_size
        if size > self.max_read_bytes:
            raise ToolError(
                f"File '{path}' is {size} bytes, exceeding max_read_bytes ({self.max_read_bytes})."
            )

        raw_bytes = target_file.read_bytes()
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError(f"File '{path}' is binary or not valid UTF-8 text.") from exc

        if policy_engine is not None:
            from sovereign_workbench.retrieval.markdown_docs import parse_frontmatter

            metadata, _ = parse_frontmatter(text)
            raw_tags = metadata.get("tags")
            tags = (
                [str(t).strip() for t in raw_tags if str(t).strip()]
                if isinstance(raw_tags, list)
                else ([str(raw_tags).strip()] if isinstance(raw_tags, str) and raw_tags.strip() else [])
            )
            policy_engine.authorize_document_tags(role or "", tags, doc_path=path)

        return text
