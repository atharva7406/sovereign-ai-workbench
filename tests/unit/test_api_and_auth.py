"""Unit tests for JWT auth and FastAPI endpoints."""

import sys
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

# Ensure src is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from sovereign_workbench.api.main import create_app
from sovereign_workbench.auth.jwt_auth import DEMO_USERS, create_access_token
from sovereign_workbench.models.base import ModelAdapter
from sovereign_workbench.models.config import ModelsConfig
from sovereign_workbench.models.types import (
    ModelResponse,
    ModelServiceUnavailableError,
    ModelTimeoutError,
)


class TestApiAndAuth(unittest.TestCase):
    """Tests for /health, /auth/login, and /chat using a mocked ModelAdapter."""

    def setUp(self):
        self.config_path = PROJECT_ROOT / "config" / "models.json"
        self.config = ModelsConfig.from_file(self.config_path)
        self.mock_adapter = MagicMock(spec=ModelAdapter)
        self.app = create_app(config=self.config, adapter=self.mock_adapter)
        self.client = TestClient(self.app)

    def _login(self, username: str = "analyst") -> str:
        resp = self.client.post(
            "/auth/login",
            json={"username": username, "password": DEMO_USERS[username]["password"]},
        )
        self.assertEqual(resp.status_code, 200)
        return resp.json()["access_token"]

    def test_health_endpoint(self):
        """GET /health returns status, configured provider, and loaded model names."""
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertEqual(body["provider"], "ollama")
        self.assertEqual(set(body["models"]), set(self.config.models.keys()))

    def test_login_valid_and_invalid(self):
        """POST /auth/login returns token+role for valid users and 401 for invalid ones."""
        for username, expected_role in [("admin", "admin"), ("analyst", "analyst")]:
            resp = self.client.post(
                "/auth/login",
                json={"username": username, "password": DEMO_USERS[username]["password"]},
            )
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertEqual(data["role"], expected_role)
            self.assertEqual(data["token_type"], "bearer")
            self.assertTrue(len(data["access_token"]) > 10)

        bad_resp = self.client.post(
            "/auth/login",
            json={"username": "admin", "password": "wrong-password"},
        )
        self.assertEqual(bad_resp.status_code, 401)

    def test_chat_rejected_without_or_with_invalid_token(self):
        """POST /chat returns 401 when token is missing, malformed, or expired."""
        no_auth = self.client.post("/chat", json={"prompt": "Hello"})
        self.assertEqual(no_auth.status_code, 401)

        bad_auth = self.client.post(
            "/chat",
            json={"prompt": "Hello"},
            headers={"Authorization": "Bearer not-a-valid-jwt"},
        )
        self.assertEqual(bad_auth.status_code, 401)

        expired_token = create_access_token(
            username="analyst",
            role="analyst",
            expires_delta=timedelta(seconds=-10),
        )
        expired_auth = self.client.post(
            "/chat",
            json={"prompt": "Hello"},
            headers={"Authorization": f"Bearer {expired_token}"},
        )
        self.assertEqual(expired_auth.status_code, 401)

    def test_chat_succeeds_with_valid_token_and_routed_model(self):
        """POST /chat routes the prompt, calls the adapter, and returns routed metadata."""
        token = self._login("analyst")
        expected_model = self.config.task_routing["code"]
        self.mock_adapter.generate.return_value = ModelResponse(
            content="def add(a, b): return a + b",
            model=expected_model,
        )

        resp = self.client.post(
            "/chat",
            json={"prompt": "Write a Python function to add two numbers."},
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["response"], "def add(a, b): return a + b")
        self.assertEqual(body["model_used"], expected_model)
        self.assertEqual(body["task_type"], "code")
        self.assertTrue(len(body["routing_reason"]) > 0)
        self.assertEqual(body["user_role"], "analyst")
        self.mock_adapter.generate.assert_called_once()

    def test_chat_invalid_task_hint_and_empty_prompt_return_400(self):
        """POST /chat maps ValueError from TaskRouter to HTTP 400."""
        token = self._login("admin")
        headers = {"Authorization": f"Bearer {token}"}

        bad_hint = self.client.post(
            "/chat",
            json={"prompt": "Hello", "task_hint": "unknown_task"},
            headers=headers,
        )
        self.assertEqual(bad_hint.status_code, 400)

        empty_prompt = self.client.post(
            "/chat",
            json={"prompt": "   "},
            headers=headers,
        )
        self.assertEqual(empty_prompt.status_code, 400)

    def test_chat_maps_adapter_errors_to_503_and_504(self):
        """POST /chat maps ModelServiceUnavailableError->503 and ModelTimeoutError->504."""
        token = self._login("admin")
        headers = {"Authorization": f"Bearer {token}"}

        self.mock_adapter.generate.side_effect = ModelServiceUnavailableError("Ollama offline")
        resp_503 = self.client.post("/chat", json={"prompt": "Hello"}, headers=headers)
        self.assertEqual(resp_503.status_code, 503)

        self.mock_adapter.generate.side_effect = ModelTimeoutError("Request timed out")
        resp_504 = self.client.post("/chat", json={"prompt": "Hello"}, headers=headers)
        self.assertEqual(resp_504.status_code, 504)


if __name__ == "__main__":
    unittest.main()
