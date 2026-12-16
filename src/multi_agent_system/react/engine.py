"""From-scratch bounded ReAct reasoning and acting loop.

The engine uses only the provider-neutral LanguageModel interface and ToolRegistry.
It parses JSON actions, records the trajectory and stops at a final answer or the
configured iteration limit.
"""

from dataclasses import dataclass
import json
from typing import Any

from ..llm import LanguageModel, LLMResponse
from .tools import ToolRegistry


@dataclass(frozen=True, slots=True)
class ReActStep:
    """Represent one iteration of a ReAct trajectory.

    Attributes:
        iteration: One-based iteration number.
        thought: Model reasoning text when supplied.
        action: Tool name or None for a final answer.
        action_input: Arguments supplied for a tool action.
        observation: Tool or parser result observed by the loop.
    """

    iteration: int
    thought: str
    action: str | None
    action_input: dict[str, Any]
    observation: str


@dataclass(frozen=True, slots=True)
class ReActResult:
    """Represent the outcome of a bounded ReAct execution.

    Attributes:
        answer: Final answer or best available status text.
        status: completed, max_iterations or invalid_output.
        steps: Ordered trajectory entries.
    """

    answer: str
    status: str
    steps: tuple[ReActStep, ...]


class ReActEngine:
    """Execute a provider-neutral, JSON-based ReAct loop."""

    def __init__(
        self,
        model: LanguageModel,
        tools: ToolRegistry,
        max_iterations: int = 6,
        tool_retries: int = 1,
    ) -> None:
        """Initialize the bounded ReAct engine.

        Args:
            model: Provider implementing generate(prompt, system_prompt).
            tools: Registered tools available to the agent.
            max_iterations: Maximum thought/action iterations.
            tool_retries: Additional attempts after the first tool failure.

        Raises:
            ValueError: If iteration or retry limits are not positive.
        """
        if max_iterations < 1:
            raise ValueError("max_iterations must be at least 1")
        if tool_retries < 0:
            raise ValueError("tool_retries cannot be negative")
        self.model = model
        self.tools = tools
        self.max_iterations = max_iterations
        self.tool_retries = tool_retries

    @staticmethod
    def _parse_response(text: str) -> dict[str, Any]:
        """Parse a JSON ReAct response, accepting a fenced JSON block."""
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 3:
                cleaned = "\n".join(lines[1:-1])
        return json.loads(cleaned)

    def _system_prompt(self) -> str:
        """Build instructions for one JSON-only ReAct response per iteration."""
        return (
            "You are a bounded ReAct agent. Return exactly one JSON object. "
            "To use a tool, return {\"thought\":string,\"action\":string,"
            "\"action_input\":object}. To finish, return {\"thought\":string,"
            "\"final\":string}. Never include markdown or text outside JSON. "
            f"Available tools:\n{self.tools.describe()}"
        )

    def run(self, task: str) -> ReActResult:
        """Run the task until a final answer or stopping limit is reached.

        Args:
            task: Human-readable task to solve using available tools.

        Returns:
            ReActResult: Answer, completion status and complete step trajectory.
        """
        steps: list[ReActStep] = []
        transcript = task

        for iteration in range(1, self.max_iterations + 1):
            response: LLMResponse = self.model.generate(transcript, self._system_prompt())
            try:
                parsed = self._parse_response(response.content)
            except (json.JSONDecodeError, TypeError):
                step = ReActStep(iteration, "", None, {}, "Invalid JSON; return one JSON object.")
                steps.append(step)
                transcript += f"\nObservation: {step.observation}"
                continue

            if not isinstance(parsed, dict):
                step = ReActStep(iteration, "", None, {}, "Invalid response; expected a JSON object.")
                steps.append(step)
                transcript += f"\nObservation: {step.observation}"
                continue

            thought = parsed.get("thought")
            thought_text = thought if isinstance(thought, str) else ""

            if "final" in parsed:
                final = parsed["final"]
                answer = final if isinstance(final, str) and final.strip() else "Final answer was not text"
                steps.append(ReActStep(iteration, thought_text, None, {}, "Final answer"))
                return ReActResult(answer, "completed", tuple(steps))

            action = parsed.get("action")
            action_input = parsed.get("action_input", {})
            if not isinstance(action, str) or not isinstance(action_input, dict):
                observation = "Invalid action; action must be a string and action_input must be an object."
            else:
                observation = self._execute_with_retries(action, action_input)

            steps.append(ReActStep(iteration, thought_text, action if isinstance(action, str) else None,
                                     action_input if isinstance(action_input, dict) else {}, observation))
            transcript += f"\nThought: {thought_text}\nAction: {action}\nObservation: {observation}"

        return ReActResult(
            answer="Maximum ReAct iterations reached without a final answer",
            status="max_iterations",
            steps=tuple(steps),
        )

    def _execute_with_retries(self, action: str, arguments: dict[str, Any]) -> str:
        """Execute a tool, retrying configured failures once per additional retry."""
        for attempt in range(self.tool_retries + 1):
            try:
                result = self.tools.execute(action, arguments)
                return json.dumps(result, default=str, ensure_ascii=False)
            except Exception as exc:
                if attempt >= self.tool_retries:
                    return f"Tool error: {exc}"
        return "Tool execution ended unexpectedly"
