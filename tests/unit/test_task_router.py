"""Unit tests for TaskRouter."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

# Ensure src is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sovereign_workbench.models.config import ModelsConfig
from sovereign_workbench.router import RoutingDecision, TaskRouter


class TestTaskRouter(unittest.TestCase):
    """Unit tests for deterministic TaskRouter classification and config routing."""

    def setUp(self):
        self.config_path = PROJECT_ROOT / "config" / "models.json"
        self.config = ModelsConfig.from_file(self.config_path)
        self.router = TaskRouter(self.config)

    def test_code_prompt_routes_to_code_model(self):
        """Code-related prompts route to the configured 'code' model."""
        decision = self.router.route("Write a Python function to parse this SQL query.")
        self.assertIsInstance(decision, RoutingDecision)
        self.assertEqual(decision.task_type, "code")
        self.assertEqual(decision.model_name, self.config.task_routing["code"])
        self.assertTrue(len(decision.reason) > 0)

    def test_code_fence_routes_to_code_model(self):
        """Prompts containing markdown code fences route to 'code'."""
        decision = self.router.route("Can you review this?\n```sql\nSELECT * FROM users;\n```")
        self.assertEqual(decision.task_type, "code")
        self.assertEqual(decision.model_name, self.config.task_routing["code"])

    def test_document_prompt_routes_to_document_model(self):
        """Document-related prompts route to the configured 'document' model."""
        decision = self.router.route("Please summarize this PDF inspection report and draft an approval note.")
        self.assertEqual(decision.task_type, "document")
        self.assertEqual(decision.model_name, self.config.task_routing["document"])
        self.assertTrue(len(decision.reason) > 0)

    def test_general_prompt_routes_to_general_model(self):
        """General prompts without specialized keywords route to 'general'."""
        decision = self.router.route("What is the capital of France?")
        self.assertEqual(decision.task_type, "general")
        self.assertEqual(decision.model_name, self.config.task_routing["general"])
        self.assertTrue(len(decision.reason) > 0)

    def test_explicit_valid_task_hint_overrides_classification(self):
        """A valid task_hint overrides keyword classification with reason 'explicit task_hint'."""
        decision = self.router.route(
            "Write a Python debugging script.",
            task_hint="document",
        )
        self.assertEqual(decision.task_type, "document")
        self.assertEqual(decision.model_name, self.config.task_routing["document"])
        self.assertEqual(decision.reason, "explicit task_hint")

    def test_invalid_task_hint_raises_value_error(self):
        """An unknown task_hint raises ValueError."""
        with self.assertRaises(ValueError):
            self.router.route("Hello there", task_hint="nonexistent_task")

    def test_empty_prompt_raises_value_error(self):
        """Empty or whitespace-only prompts raise ValueError."""
        with self.assertRaises(ValueError):
            self.router.route("")
        with self.assertRaises(ValueError):
            self.router.route("   \n\t  ")

    def test_swapping_code_model_in_config_changes_routed_model(self):
        """Changing the 'code' model in config changes routing without modifying router code."""
        custom_config_data = {
            "default_provider": "ollama",
            "providers": {
                "ollama": {
                    "base_url": "http://localhost:11434",
                    "timeout_seconds": 120.0,
                }
            },
            "task_routing": {
                "code": "aya-expanse:8b",
                "document": "gemma3:latest",
                "general": "gemma3:latest",
            },
            "models": {
                "gemma3:latest": {"display_name": "Gemma 3", "provider": "ollama"},
                "aya-expanse:8b": {"display_name": "Aya Expanse 8B", "provider": "ollama"},
            },
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "models.json"
            tmp_path.write_text(json.dumps(custom_config_data), encoding="utf-8")
            custom_config = ModelsConfig.from_file(tmp_path)

        custom_router = TaskRouter(custom_config)
        decision = custom_router.route("Debug this Python script.")
        self.assertEqual(decision.task_type, "code")
        self.assertEqual(decision.model_name, "aya-expanse:8b")

    def test_missing_task_type_falls_back_to_general(self):
        """If a classified task type is absent from task_routing, fall back to 'general'."""
        partial_config_data = {
            "default_provider": "ollama",
            "providers": {
                "ollama": {"base_url": "http://localhost:11434", "timeout_seconds": 120.0}
            },
            "task_routing": {
                "general": "gemma3:latest",
            },
            "models": {
                "gemma3:latest": {"display_name": "Gemma 3", "provider": "ollama"},
            },
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "models.json"
            tmp_path.write_text(json.dumps(partial_config_data), encoding="utf-8")
            partial_config = ModelsConfig.from_file(tmp_path)

        partial_router = TaskRouter(partial_config)
        decision = partial_router.route("Write a Python function.")
        self.assertEqual(decision.task_type, "general")
        self.assertEqual(decision.model_name, "gemma3:latest")


if __name__ == "__main__":
    unittest.main()
