"""State definition for the LangGraph tool-calling agent."""

from __future__ import annotations

from typing import Any, Dict, List, TypedDict

from sovereign_workbench.models.types import ChatMessage, ToolCall


class AgentState(TypedDict):
    """Typed state passed between LangGraph agent nodes."""

    messages: List[ChatMessage]
    model_name: str
    user_role: str
    steps: int
    max_steps: int
    tool_trace: List[Dict[str, Any]]
    pending_tool_calls: List[ToolCall]
    final_answer: str
    stopped_reason: str
