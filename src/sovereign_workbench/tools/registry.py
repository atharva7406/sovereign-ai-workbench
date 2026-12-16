"""Tool registry and Ollama-compatible schema definitions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from sovereign_workbench.tools.file_tools import ToolError, WorkspaceFileTools

if TYPE_CHECKING:
    from sovereign_workbench.policy.policy_engine import PolicyEngine
    from sovereign_workbench.retrieval.fts_index import WorkspaceKnowledgeIndex
    from sovereign_workbench.sandbox.code_sandbox import DockerCodeSandbox


@dataclass(frozen=True)
class RegisteredTool:
    """Internal record binding a callable tool to its JSON schema."""

    name: str
    description: str
    parameters: Dict[str, Any]
    func: Callable[..., str]
    pass_policy_context: bool = False

    def to_ollama_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    """Registry of callable local tools and their Ollama tool schemas."""

    def __init__(self) -> None:
        self._tools: Dict[str, RegisteredTool] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        func: Callable[..., str],
        *,
        pass_policy_context: bool = False,
    ) -> None:
        """Register a tool by name with its JSON schema and callable."""
        self._tools[name] = RegisteredTool(
            name=name,
            description=description,
            parameters=parameters,
            func=func,
            pass_policy_context=pass_policy_context,
        )

    def get_ollama_schemas(self) -> List[Dict[str, Any]]:
        """Return Ollama-compatible function tool definitions for all registered tools."""
        return [tool.to_ollama_schema() for tool in self._tools.values()]

    def execute(
        self,
        name: str,
        arguments: Dict[str, Any],
        *,
        role: Optional[str] = None,
        policy_engine: Optional[PolicyEngine] = None,
    ) -> str:
        """Execute a registered tool by name with the given keyword arguments."""
        if policy_engine is not None:
            policy_engine.authorize_tool(role or "", name)

        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(f"Unknown tool: '{name}'")
        if not isinstance(arguments, dict):
            raise ToolError(f"Tool arguments for '{name}' must be a JSON object.")

        try:
            if tool.pass_policy_context:
                if "role" in arguments or "policy_engine" in arguments:
                    raise ToolError(f"Invalid reserved argument for tool '{name}'.")
                return tool.func(**arguments, role=role, policy_engine=policy_engine)
            return tool.func(**arguments)
        except TypeError as exc:
            raise ToolError(f"Invalid arguments for tool '{name}': {exc}") from exc


def build_default_tool_registry(
    workspace_root: Path,
    code_sandbox: Optional[DockerCodeSandbox] = None,
    knowledge_index: Optional[WorkspaceKnowledgeIndex] = None,
) -> ToolRegistry:
    """Build a ToolRegistry pre-populated with sandboxed workspace file tools."""
    file_tools = WorkspaceFileTools(workspace_root=workspace_root)
    registry = ToolRegistry()

    registry.register(
        name="list_files",
        description="List non-hidden files and directories inside the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "subdir": {
                    "type": "string",
                    "description": "Relative subdirectory path within the workspace (default '.').",
                }
            },
            "required": [],
        },
        func=file_tools.list_files,
    )

    registry.register(
        name="read_file",
        description="Read the UTF-8 text contents of a file inside the workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file inside the workspace.",
                }
            },
            "required": ["path"],
        },
        func=file_tools.read_file,
        pass_policy_context=True,
    )

    if knowledge_index is not None:
        registry.register(
            name="search_docs",
            description="Search workspace Markdown and text documents using SQLite FTS5.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (error code, keyword, or phrase).",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of matching sections to return (default 5).",
                    },
                },
                "required": ["query"],
            },
            func=knowledge_index.search,
            pass_policy_context=True,
        )

        registry.register(
            name="read_section",
            description="Read a specific heading section from a workspace document with line citations.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path to the document inside the workspace.",
                    },
                    "heading": {
                        "type": "string",
                        "description": "Section heading title (exact or partial match).",
                    },
                },
                "required": ["path", "heading"],
            },
            func=knowledge_index.read_section,
            pass_policy_context=True,
        )

    if code_sandbox is not None:
        registry.register(
            name="run_python",
            description="Execute a short Python 3 script inside an isolated, network-disabled sandbox.",
            parameters={
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python 3 source code to execute.",
                    }
                },
                "required": ["code"],
            },
            func=code_sandbox.execute_as_tool,
        )

    return registry
