"""Ollama model adapter implementation."""

from __future__ import annotations

import json
import re
import socket
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Sequence

from sovereign_workbench.models.base import ModelAdapter
from sovereign_workbench.models.types import (
    ChatMessage,
    ModelResponse,
    ModelResponseError,
    ModelServiceUnavailableError,
    ModelTimeoutError,
    ToolCall,
)

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)


def _coerce_arguments(raw_args: Any) -> Optional[Dict[str, Any]]:
    """Convert dict or JSON-string tool arguments into a dict, or None if invalid."""
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            decoded = json.loads(stripped)
        except ValueError:
            return None
        return decoded if isinstance(decoded, dict) else None
    return None


def _parse_native_tool_calls(raw_tool_calls: Any) -> List[ToolCall]:
    """Parse Ollama's native message.tool_calls list into ToolCall objects."""
    if not isinstance(raw_tool_calls, list):
        return []

    parsed_calls: List[ToolCall] = []
    for item in raw_tool_calls:
        if not isinstance(item, dict):
            continue
        func = item.get("function")
        if isinstance(func, dict):
            name = func.get("name")
            raw_args = func.get("arguments", {})
        else:
            name = item.get("name")
            raw_args = item.get("arguments", {})

        if not isinstance(name, str) or not name.strip():
            continue

        args = _coerce_arguments(raw_args)
        if args is None:
            continue

        raw_id = item.get("id")
        call_id = raw_id if isinstance(raw_id, str) and raw_id else None
        parsed_calls.append(ToolCall(name=name, arguments=args, call_id=call_id))

    return parsed_calls


def _extract_calls_from_json_value(value: Any) -> List[ToolCall]:
    """Convert a decoded JSON dict or list of dicts into ToolCall objects."""
    candidates = value if isinstance(value, list) else [value]
    calls: List[ToolCall] = []
    for item in candidates:
        if not isinstance(item, dict):
            continue
        name = item.get("name")
        if not isinstance(name, str) or not name.strip() or "arguments" not in item:
            continue
        args = _coerce_arguments(item.get("arguments"))
        if args is None:
            continue
        raw_id = item.get("call_id") or item.get("id")
        call_id = raw_id if isinstance(raw_id, str) and raw_id else None
        calls.append(ToolCall(name=name, arguments=args, call_id=call_id))
    return calls


def parse_fallback_tool_calls(content: str) -> List[ToolCall]:
    """Extract JSON tool call objects from raw JSON or ```json``` blocks in content."""
    if not isinstance(content, str) or not content.strip():
        return []

    stripped = content.strip()
    try:
        decoded = json.loads(stripped)
        calls = _extract_calls_from_json_value(decoded)
        if calls:
            return calls
    except ValueError:
        pass

    calls: List[ToolCall] = []
    for match in _FENCED_JSON_RE.finditer(content):
        block = match.group(1).strip()
        if not block:
            continue
        try:
            decoded = json.loads(block)
        except ValueError:
            continue
        calls.extend(_extract_calls_from_json_value(decoded))

    return calls


class OllamaAdapter(ModelAdapter):
    """Adapter communicating with Ollama's local HTTP API (/api/chat).

    Features:
    - Direct HTTP communication using standard library urllib (no external dependencies).
    - Enforces non-streaming generation for Milestone 1.
    - Translates network failures, HTTP errors, timeouts, and malformed schemas into clean domain exceptions.
    """

    def __init__(self, base_url: str = "http://localhost:11434", default_timeout: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.default_timeout = default_timeout

    def generate(
        self,
        messages: Sequence[ChatMessage],
        model: str,
        *,
        options: Optional[Dict[str, Any]] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        **kwargs: Any,
    ) -> ModelResponse:
        """Call Ollama /api/chat endpoint to generate a response.

        Args:
            messages: List or tuple of ChatMessage objects.
            model: Name of the model (e.g. 'gemma3:latest', 'qwen3:8b').
            options: Optional inference options (e.g. temperature, seed, num_predict).
            tools: Optional sequence of JSON-schema tool definitions.
            **kwargs: Extra arguments passed to request (such as request-specific timeout).
        """
        if not messages:
            raise ValueError("Messages list cannot be empty.")
        if not model or not model.strip():
            raise ValueError("Model name must be provided.")

        timeout = kwargs.get("timeout", self.default_timeout)
        endpoint = f"{self.base_url}/api/chat"

        payload: Dict[str, Any] = {
            "model": model,
            "messages": [msg.to_dict() for msg in messages],
            "stream": False,
        }

        if options:
            payload["options"] = options
        if tools is not None:
            payload["tools"] = list(tools)

        data_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=data_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                status_code = response.getcode()
                raw_bytes = response.read()

        except urllib.error.HTTPError as exc:
            error_detail = ""
            try:
                error_body = exc.read().decode("utf-8", errors="replace")
                error_detail = f": {error_body}"
            except Exception:
                pass
            raise ModelResponseError(
                f"Ollama HTTP error {exc.code} for endpoint '{endpoint}'{error_detail}"
            ) from exc

        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise ModelTimeoutError(
                    f"Ollama request to '{endpoint}' timed out after {timeout}s."
                ) from exc
            raise ModelServiceUnavailableError(
                f"Failed to connect to Ollama at '{self.base_url}': {exc.reason}"
            ) from exc

        except (socket.timeout, TimeoutError) as exc:
            raise ModelTimeoutError(
                f"Ollama request to '{endpoint}' timed out after {timeout}s."
            ) from exc

        except Exception as exc:
            raise ModelResponseError(f"Unexpected connection error with Ollama: {exc}") from exc

        # Parse JSON response
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise ModelResponseError(
                f"Malformed JSON response from Ollama at '{endpoint}': {exc}"
            ) from exc

        # Extract message content and tool calls
        try:
            message_obj = parsed["message"]
            if not isinstance(message_obj, dict):
                raise TypeError("message must be a JSON object")
            raw_tool_calls = message_obj.get("tool_calls")
            has_content = "content" in message_obj and message_obj["content"] is not None
            if not has_content and not raw_tool_calls:
                raise KeyError("content")
            content = message_obj.get("content") or ""
            role = message_obj.get("role", "assistant")
        except (KeyError, TypeError) as exc:
            raise ModelResponseError(
                f"Unexpected response schema from Ollama: missing 'message.content'. Response was: {parsed}"
            ) from exc

        tool_calls = _parse_native_tool_calls(raw_tool_calls)
        if tools is not None and not tool_calls:
            tool_calls = parse_fallback_tool_calls(content)

        return ModelResponse(
            content=content,
            model=parsed.get("model", model),
            role=role,
            tool_calls=tool_calls,
            raw=parsed,
        )
