"""Unit tests for tool calling data contracts and OllamaAdapter tool parsing."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# Ensure src is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sovereign_workbench.models.ollama import OllamaAdapter, parse_fallback_tool_calls
from sovereign_workbench.models.types import ChatMessage, ToolCall

SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from disk.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
]


def _mock_urlopen_response(payload: dict) -> MagicMock:
    mock_resp = MagicMock()
    mock_resp.getcode.return_value = 200
    mock_resp.read.return_value = json.dumps(payload).encode("utf-8")
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = None
    return mock_resp


class TestToolCallingContractsAndAdapter(unittest.TestCase):
    """Tests for ToolCall, ChatMessage.to_dict, and OllamaAdapter tool-calling."""

    def setUp(self):
        self.adapter = OllamaAdapter(base_url="http://localhost:11434", default_timeout=5.0)
        self.messages = [ChatMessage(role="user", content="Read README.md")]

    def test_chat_message_to_dict_backward_compatibility(self):
        """ChatMessage.to_dict omits tool_calls/tool_name when unset and includes them when set."""
        plain = ChatMessage(role="user", content="Hello")
        self.assertEqual(plain.to_dict(), {"role": "user", "content": "Hello"})

        tool_msg = ChatMessage(role="tool", content="file body", tool_name="read_file")
        self.assertEqual(
            tool_msg.to_dict(),
            {"role": "tool", "content": "file body", "tool_name": "read_file"},
        )

        assistant_msg = ChatMessage(
            role="assistant",
            content="",
            tool_calls=[{"function": {"name": "read_file", "arguments": {"path": "README.md"}}}],
        )
        self.assertIn("tool_calls", assistant_msg.to_dict())
        self.assertNotIn("tool_name", assistant_msg.to_dict())

    @patch("urllib.request.urlopen")
    def test_tools_forwarded_when_provided_and_omitted_when_none(self, mock_urlopen):
        """Payload includes 'tools' only when tools is provided."""
        mock_urlopen.return_value = _mock_urlopen_response(
            {"model": "qwen3:8b", "message": {"role": "assistant", "content": "ok"}}
        )

        self.adapter.generate(messages=self.messages, model="qwen3:8b")
        sent_without_tools = json.loads(mock_urlopen.call_args[0][0].data.decode("utf-8"))
        self.assertNotIn("tools", sent_without_tools)

        self.adapter.generate(messages=self.messages, model="qwen3:8b", tools=SAMPLE_TOOLS)
        sent_with_tools = json.loads(mock_urlopen.call_args[0][0].data.decode("utf-8"))
        self.assertEqual(sent_with_tools["tools"], SAMPLE_TOOLS)

    @patch("urllib.request.urlopen")
    def test_native_tool_calls_dict_and_json_string_arguments(self, mock_urlopen):
        """Native Ollama message.tool_calls parses dict and JSON-string arguments."""
        mock_urlopen.return_value = _mock_urlopen_response(
            {
                "model": "qwen3:8b",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "function": {
                                "name": "read_file",
                                "arguments": {"path": "README.md"},
                            },
                        },
                        {
                            "function": {
                                "name": "list_dir",
                                "arguments": '{"path": "src"}',
                            },
                        },
                    ],
                },
            }
        )

        resp = self.adapter.generate(messages=self.messages, model="qwen3:8b", tools=SAMPLE_TOOLS)
        self.assertEqual(resp.content, "")
        self.assertEqual(
            resp.tool_calls,
            [
                ToolCall(name="read_file", arguments={"path": "README.md"}, call_id="call_1"),
                ToolCall(name="list_dir", arguments={"path": "src"}, call_id=None),
            ],
        )

    @patch("urllib.request.urlopen")
    def test_fallback_parser_invoked_only_when_tools_provided(self, mock_urlopen):
        """Fallback parser extracts JSON tool calls only when tools are provided."""
        raw_json_content = '{"name": "read_file", "arguments": {"path": "pyproject.toml"}}'
        mock_urlopen.return_value = _mock_urlopen_response(
            {"model": "gemma3:latest", "message": {"role": "assistant", "content": raw_json_content}}
        )

        # Without tools -> fallback parser must NOT run
        resp_no_tools = self.adapter.generate(messages=self.messages, model="gemma3:latest")
        self.assertEqual(resp_no_tools.tool_calls, [])

        # With tools -> fallback parser extracts ToolCall
        resp_with_tools = self.adapter.generate(
            messages=self.messages, model="gemma3:latest", tools=SAMPLE_TOOLS
        )
        self.assertEqual(
            resp_with_tools.tool_calls,
            [ToolCall(name="read_file", arguments={"path": "pyproject.toml"})],
        )

    def test_parse_fallback_tool_calls_raw_fenced_prose_and_malformed(self):
        """Fallback parser handles raw JSON, ```json``` blocks, prose, and malformed JSON."""
        fenced = (
            "I will inspect that file now.\n"
            "```json\n"
            '{"name": "read_file", "arguments": {"path": "README.md"}}\n'
            "```"
        )
        self.assertEqual(
            parse_fallback_tool_calls(fenced),
            [ToolCall(name="read_file", arguments={"path": "README.md"})],
        )

        prose = "Here is a normal assistant response without any tool calls."
        self.assertEqual(parse_fallback_tool_calls(prose), [])

        malformed = '```json\n{"name": "read_file", "arguments": {bad json\n```'
        self.assertEqual(parse_fallback_tool_calls(malformed), [])


if __name__ == "__main__":
    unittest.main()
