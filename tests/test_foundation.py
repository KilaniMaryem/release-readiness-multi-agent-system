"""Unit tests for configuration, logging and model abstractions.

The tests use a deterministic mock provider and require no running Ollama server.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import unittest

from multi_agent_system.config import Settings, get_settings
from multi_agent_system.llm import LLMResponse, MockLanguageModel
from multi_agent_system.logging_config import configure_logging


class SettingsTests(unittest.TestCase):
    """Verify environment-based settings and validation behavior."""

    def test_default_settings_are_machine_independent(self) -> None:
        """Defaults should target local Ollama without machine-specific paths."""
        settings = Settings()

        self.assertEqual(settings.ollama_base_url, "http://127.0.0.1:11434")
        self.assertEqual(settings.ollama_model, "llama3.1:latest")

    def test_timeout_must_be_positive(self) -> None:
        """Invalid timeout values should fail early instead of reaching the provider."""
        import os

        previous = os.environ.get("OLLAMA_TIMEOUT_SECONDS")
        os.environ["OLLAMA_TIMEOUT_SECONDS"] = "0"
        try:
            with self.assertRaises(ValueError):
                get_settings()
        finally:
            if previous is None:
                os.environ.pop("OLLAMA_TIMEOUT_SECONDS", None)
            else:
                os.environ["OLLAMA_TIMEOUT_SECONDS"] = previous


class ModelTests(unittest.TestCase):
    """Verify provider-neutral model behavior and mock determinism."""

    def test_mock_provider_returns_exact_configured_response(self) -> None:
        """A known prompt should always return the configured mock response."""
        model = MockLanguageModel({"Assess release": "APPROVE"})

        response = model.generate("Assess release")

        self.assertIsInstance(response, LLMResponse)
        self.assertEqual(response.content, "APPROVE")
        self.assertEqual(response.model, "mock-language-model")

    def test_mock_provider_returns_deterministic_fallback(self) -> None:
        """Unknown prompts should return the same fallback on repeated calls."""
        model = MockLanguageModel()

        first = model.generate("Unknown")
        second = model.generate("Unknown")

        self.assertEqual(first, second)


class LoggingTests(unittest.TestCase):
    """Verify foundational logging behavior."""

    def test_invalid_logging_level_is_rejected(self) -> None:
        """Logging setup should reject unknown level names."""
        with self.assertRaises(ValueError):
            configure_logging("NOT_A_LEVEL")


if __name__ == "__main__":
    unittest.main()
