"""Stdlib SQLite FTS5 workspace knowledge index and section reader."""

from __future__ import annotations

import re
import sqlite3
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

from sovereign_workbench.retrieval.markdown_docs import (
    extract_sections,
    parse_document_with_offset,
)
from sovereign_workbench.tools.file_tools import ToolError, _resolve_safe_path

if TYPE_CHECKING:
    from sovereign_workbench.policy.policy_engine import PolicyEngine

_SUPPORTED_SUFFIXES = {".md", ".txt"}
_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*")


def sanitize_fts5_query(query: str) -> str:
    """Convert an arbitrary user query into a safe SQLite FTS5 MATCH expression."""
    tokens = _FTS_TOKEN_RE.findall(query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


def _normalize_tags(raw_tags: object) -> List[str]:
    if isinstance(raw_tags, list):
        return [str(t).strip().lower() for t in raw_tags if str(t).strip()]
    if isinstance(raw_tags, str) and raw_tags.strip():
        return [t.strip().lower() for t in raw_tags.split(",") if t.strip()]
    return []


class WorkspaceKnowledgeIndex:
    """In-memory SQLite FTS5 index over workspace Markdown and text documents."""

    def __init__(self, workspace_root: Path) -> None:
        self.workspace_root = Path(workspace_root)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._doc_tags: Dict[str, List[str]] = {}
        self._init_schema()
        self.rebuild()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS docs_fts USING fts5(
                    doc_path,
                    heading,
                    tags,
                    content,
                    start_line UNINDEXED,
                    end_line UNINDEXED
                )
                """
            )
            self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def rebuild(self) -> None:
        """Index all non-hidden .md and .txt files in workspace_root."""
        with self._lock:
            self._conn.execute("DELETE FROM docs_fts")
            self._doc_tags.clear()

            if not self.workspace_root.is_dir():
                self._conn.commit()
                return

            workspace_resolved = self.workspace_root.resolve()
            for file_path in sorted(workspace_resolved.rglob("*")):
                if not file_path.is_file() or file_path.suffix.lower() not in _SUPPORTED_SUFFIXES:
                    continue
                rel = file_path.relative_to(workspace_resolved)
                if any(part.startswith(".") for part in rel.parts):
                    continue

                try:
                    text = file_path.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    continue

                rel_posix = rel.as_posix()
                metadata, body, offset = parse_document_with_offset(text)
                tags = _normalize_tags(metadata.get("tags"))
                self._doc_tags[rel_posix] = tags
                tags_str = " ".join(tags)

                sections = extract_sections(body, line_offset=offset)
                for sec in sections:
                    self._conn.execute(
                        "INSERT INTO docs_fts (doc_path, heading, tags, content, start_line, end_line) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (rel_posix, sec.heading, tags_str, sec.content, sec.start_line, sec.end_line),
                    )

            self._conn.commit()

    def search(
        self,
        query: str,
        *,
        limit: int = 5,
        role: Optional[str] = None,
        policy_engine: Optional[PolicyEngine] = None,
    ) -> str:
        """Search indexed sections and filter out restricted documents before returning."""
        if not isinstance(query, str) or not query.strip():
            raise ToolError("Search query must be a non-empty string.")

        safe_query = sanitize_fts5_query(query)
        if not safe_query:
            return "No matching documents found."

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    doc_path,
                    heading,
                    start_line,
                    end_line,
                    snippet(docs_fts, 3, '[', ']', '...', 24)
                FROM docs_fts
                WHERE docs_fts MATCH ?
                ORDER BY bm25(docs_fts)
                """,
                (safe_query,),
            ).fetchall()
            doc_tags_snapshot = dict(self._doc_tags)

        results: List[str] = []
        for doc_path, heading, start_line, end_line, snippet_text in rows:
            doc_tags = doc_tags_snapshot.get(doc_path, [])
            if policy_engine is not None and not policy_engine.is_document_allowed(
                role or "", doc_tags
            ):
                continue
            compact_snippet = " ".join(str(snippet_text).split())
            results.append(
                f"- {doc_path}#{heading} (lines {start_line}-{end_line}): {compact_snippet}"
            )
            if len(results) >= max(1, limit):
                break

        if not results:
            return "No matching documents found."
        return "\n".join(results)

    def read_section(
        self,
        path: str,
        heading: str,
        *,
        role: Optional[str] = None,
        policy_engine: Optional[PolicyEngine] = None,
    ) -> str:
        """Read a specific Markdown section by heading with RBAC and path-traversal checks."""
        if not isinstance(heading, str) or not heading.strip():
            raise ToolError("Section heading must be a non-empty string.")

        target_file = _resolve_safe_path(self.workspace_root, path)
        if not target_file.is_file():
            raise ToolError(f"File not found: '{path}'")

        try:
            text = target_file.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise ToolError(f"File '{path}' is binary or not valid UTF-8 text.") from exc

        rel_posix = target_file.relative_to(self.workspace_root.resolve()).as_posix()
        metadata, body, offset = parse_document_with_offset(text)
        tags = _normalize_tags(metadata.get("tags"))

        if policy_engine is not None:
            policy_engine.authorize_document_tags(role or "", tags, doc_path=rel_posix)

        sections = extract_sections(body, line_offset=offset)
        needle = heading.strip().lower()

        matched = next((s for s in sections if s.heading.lower() == needle), None)
        if matched is None:
            matched = next((s for s in sections if needle in s.heading.lower()), None)

        if matched is None:
            available = ", ".join(s.heading for s in sections) or "(none)"
            raise ToolError(
                f"Section '{heading}' not found in '{rel_posix}'. "
                f"Available headings: {available}"
            )

        return (
            f"{rel_posix}#{matched.heading} "
            f"(lines {matched.start_line}-{matched.end_line})\n\n{matched.content}"
        )
