"""Unit tests for the ReAct loop and tool registry.

All tests use in-memory mock models and mock tools; no local model process or network
service is required.
"""

from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from multi_agent_system.llm import LLMResponse
from multi_agent_system.react.engine import ReActEngine
from multi_agent_system.react.tools import ToolError, ToolRegistry, ToolSpec


class SequenceLanguageModel:
    """Return predefined responses in call order for deterministic trajectory tests."""

    def __init__(self, responses: list[str]) -> None:
        """Initialize the mock provider with a response sequence."""
        self.responses = iter(responses)

    def generate(self, prompt: str, system_prompt: str | None = None) -> LLMResponse:
        """Return the next sequence item or raise if the loop exceeds expectations."""
        del prompt, system_prompt
        return LLMResponse(content=next(self.responses), model="sequence-mock")


class ReActTests(unittest.TestCase):
    """Verify tool execution, stopping conditions and failure recovery."""

    def test_completes_with_final_answer(self) -> None:
        """A final JSON response should stop the loop with completed status."""
        model = SequenceLanguageModel(['{"thought":"Done","final":"APPROVE"}'])

        result = ReActEngine(model, ToolRegistry(), max_iterations=3).run("Assess release")

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.answer, "APPROVE")
        self.assertEqual(len(result.steps), 1)

    def test_executes_registered_tool_and_observes_result(self) -> None:
        """A tool action should execute and provide an observation to later steps."""
        registry = ToolRegistry()
        registry.register(ToolSpec("count", "Count text", lambda args: len(str(args["text"]))))
        model = SequenceLanguageModel([
            '{"thought":"Count the evidence","action":"count","action_input":{"text":"tests"}}',
            '{"thought":"Use the observation","final":"5 tests characters"}',
        ])

        result = ReActEngine(model, registry, max_iterations=3).run("Count evidence")

        self.assertEqual(result.status, "completed")
        self.assertIn("5", result.steps[0].observation)

    def test_unknown_tool_returns_observation(self) -> None:
        """Unknown tool calls should fail within the loop rather than escaping."""
        model = SequenceLanguageModel([
            '{"thought":"Try unknown","action":"missing","action_input":{}}',
            '{"thought":"Stop safely","final":"Unable to verify"}',
        ])

        result = ReActEngine(model, ToolRegistry(), max_iterations=3).run("Test fallback")

        self.assertIn("Unknown tool", result.steps[0].observation)

    def test_invalid_json_stops_only_at_iteration_limit(self) -> None:
        """Malformed output should become an observation and consume iterations."""
        model = SequenceLanguageModel(["not-json", "not-json"])

        result = ReActEngine(model, ToolRegistry(), max_iterations=2).run("Malformed response")

        self.assertEqual(result.status, "max_iterations")
        self.assertEqual(len(result.steps), 2)

    def test_max_iterations_is_respected(self) -> None:
        """Action-only responses should stop at the configured iteration limit."""
        model = SequenceLanguageModel([
            '{"thought":"Continue","action":"missing","action_input":{}}',
            '{"thought":"Continue","action":"missing","action_input":{}}',
        ])

        result = ReActEngine(model, ToolRegistry(), max_iterations=2).run("Bound loop")

        self.assertEqual(result.status, "max_iterations")
        self.assertEqual(len(result.steps), 2)

    def test_tool_failure_is_retried_then_returned_as_observation(self) -> None:
        """Tool exceptions should be retried once and reported rather than raised."""
        attempts = 0

        def fail_once(arguments: dict) -> str:
            nonlocal attempts
            del arguments
            attempts += 1
            if attempts == 1:
                raise RuntimeError("temporary failure")
            return "recovered"

        registry = ToolRegistry()
        registry.register(ToolSpec("flaky", "A test tool", fail_once))
        model = SequenceLanguageModel([
            '{"thought":"Retry","action":"flaky","action_input":{}}',
            '{"thought":"Finish","final":"Recovered"}',
        ])

        result = ReActEngine(model, registry, max_iterations=3, tool_retries=1).run("Retry tool")

        self.assertEqual(attempts, 2)
        self.assertEqual(result.steps[0].observation, '"recovered"')


class ToolRegistryTests(unittest.TestCase):
    """Verify tool registration and argument boundaries."""

    def test_duplicate_registration_is_rejected(self) -> None:
        """The same stable tool name should not be silently overwritten."""
        registry = ToolRegistry()
        registry.register(ToolSpec("git_status", "Read git state", lambda args: {}))

        with self.assertRaises(ToolError):
            registry.register(ToolSpec("git_status", "Duplicate", lambda args: {}))


if __name__ == "__main__":
    unittest.main()
