"""Vectorless workspace knowledge retrieval package."""

from sovereign_workbench.retrieval.fts_index import (
    WorkspaceKnowledgeIndex,
    sanitize_fts5_query,
)
from sovereign_workbench.retrieval.markdown_docs import (
    DocSection,
    extract_sections,
    parse_frontmatter,
)

__all__ = [
    "DocSection",
    "WorkspaceKnowledgeIndex",
    "extract_sections",
    "parse_frontmatter",
    "sanitize_fts5_query",
]
