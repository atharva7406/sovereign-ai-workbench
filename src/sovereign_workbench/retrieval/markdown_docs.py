"""Lightweight stdlib Markdown frontmatter and section parser."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")


@dataclass(frozen=True)
class DocSection:
    """A single heading-delimited section within a document."""

    heading: str
    content: str
    start_line: int
    end_line: int


def _parse_inline_or_scalar(raw_value: str) -> Any:
    val = raw_value.strip()
    if val.startswith("[") and val.endswith("]"):
        inner = val[1:-1].strip()
        if not inner:
            return []
        return [item.strip().strip("\"'") for item in inner.split(",") if item.strip()]
    return val.strip("\"'")


def parse_document_with_offset(text: str) -> Tuple[Dict[str, Any], str, int]:
    """Parse flat YAML frontmatter and return (metadata, body, body_start_line_offset)."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text, 0

    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break

    if end_idx is None:
        return {}, text, 0

    metadata: Dict[str, Any] = {}
    current_list_key: str | None = None
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- ") and current_list_key is not None:
            item = stripped[2:].strip().strip("\"'")
            if isinstance(metadata.get(current_list_key), list):
                metadata[current_list_key].append(item)
            continue

        if ":" in line:
            key, raw_val = line.split(":", 1)
            key = key.strip()
            raw_val = raw_val.strip()
            if not raw_val:
                metadata[key] = []
                current_list_key = key
            else:
                metadata[key] = _parse_inline_or_scalar(raw_val)
                current_list_key = None

    body = "\n".join(lines[end_idx + 1 :])
    return metadata, body, end_idx + 1


def parse_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
    """Parse flat YAML frontmatter and return (metadata, body)."""
    metadata, body, _ = parse_document_with_offset(text)
    return metadata, body


def extract_sections(body: str, line_offset: int = 0) -> List[DocSection]:
    """Split Markdown body on #/##/### headings with 1-based file line numbers."""
    lines = body.splitlines()
    if not lines:
        return []

    sections: List[DocSection] = []
    current_heading: str | None = None
    current_start = line_offset + 1
    current_lines: List[str] = []

    def _flush(end_line: int) -> None:
        text_block = "\n".join(current_lines).strip()
        if current_heading is not None or text_block:
            sections.append(
                DocSection(
                    heading=current_heading if current_heading is not None else "Document",
                    content=text_block,
                    start_line=current_start,
                    end_line=max(current_start, end_line),
                )
            )

    for idx, line in enumerate(lines):
        file_line = line_offset + idx + 1
        match = _HEADING_RE.match(line)
        if match:
            if current_lines or current_heading is not None:
                _flush(file_line - 1)
            current_heading = match.group(2).strip()
            current_start = file_line
            current_lines = [line]
        else:
            current_lines.append(line)

    _flush(line_offset + len(lines))
    return sections
