"""Domain types and exceptions for model adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


class ModelAdapterError(Exception):
    """Base exception for all model adapter errors."""
    pass


class ModelServiceUnavailableError(ModelAdapterError):
    """Raised when the model backend service (e.g. Ollama) is unreachable or offline."""
    pass


class ModelTimeoutError(ModelAdapterError):
    """Raised when a request to the model service times out."""
    pass


class ModelResponseError(ModelAdapterError):
    """Raised when the model service returns an HTTP error or malformed payload."""
    pass


@dataclass(frozen=True)
class ToolCall:
    """Represents a structured tool/function call requested by a model."""

    name: str
    arguments: Dict[str, Any]
    call_id: Optional[str] = None


@dataclass(frozen=True)
class ChatMessage:
    """Represents a single chat message."""

    role: str
    content: str
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls is not None:
            data["tool_calls"] = self.tool_calls
        if self.tool_name is not None:
            data["tool_name"] = self.tool_name
        return data


@dataclass(frozen=True)
class ModelResponse:
    """Represents the standardized output from a model adapter."""

    content: str
    model: str
    role: str = "assistant"
    tool_calls: List[ToolCall] = field(default_factory=list)
    raw: Optional[Dict[str, Any]] = field(default=None, repr=False)
