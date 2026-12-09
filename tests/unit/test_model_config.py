"""Unit tests for ModelsConfig environment overrides and task routing validation."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# Ensure src is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sovereign_workbench.models.config import ModelsConfig


class TestModelConfig(unittest.TestCase):
    """Unit tests for ModelsConfig."""

    def setUp(self):
        self.config_path = PROJECT_ROOT / "config" / "models.json"

    def test_ollama_base_url_env_override(self):
        """OLLAMA_BASE_URL overrides the Ollama provider base_url when non-empty."""
        with patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://host.docker.internal:11434"}):
            config = ModelsConfig.from_file(self.config_path)
        self.assertEqual(config.providers["ollama"].base_url, "http://host.docker.internal:11434")

    def test_ollama_base_url_empty_env_does_not_override(self):
        """Empty or whitespace OLLAMA_BASE_URL keeps the configured base_url."""
        with patch.dict(os.environ, {"OLLAMA_BASE_URL": "   "}):
            config = ModelsConfig.from_file(self.config_path)
        self.assertEqual(config.providers["ollama"].base_url, "http://localhost:11434")

    def test_task_routing_loads_correctly(self):
        """task_routing loads expected keys and maps to valid configured models."""
        config = ModelsConfig.from_file(self.config_path)
        self.assertEqual(config.providers["ollama"].timeout_seconds, 120.0)
        self.assertEqual(set(config.task_routing.keys()), {"code", "document", "general"})
        for task_name, model_key in config.task_routing.items():
            self.assertIn(model_key, config.models, f"Task '{task_name}' routed to unknown model '{model_key}'")

    def test_invalid_task_routing_model_raises_value_error(self):
        """An unknown model key in task_routing raises ValueError."""
        invalid_config = {
            "default_provider": "ollama",
            "providers": {
                "ollama": {
                    "base_url": "http://localhost:11434",
                    "timeout_seconds": 120.0,
                }
            },
            "task_routing": {
                "code": "nonexistent:model",
            },
            "models": {
                "gemma3:latest": {
                    "display_name": "Gemma 3 (Latest)",
                    "provider": "ollama",
                }
            },
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir) / "models.json"
            tmp_path.write_text(json.dumps(invalid_config), encoding="utf-8")

            with self.assertRaises(ValueError) as ctx:
                ModelsConfig.from_file(tmp_path)

            self.assertIn("nonexistent:model", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
