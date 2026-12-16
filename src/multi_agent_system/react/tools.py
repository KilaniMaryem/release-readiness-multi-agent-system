"""Tool registration and synchronous invocation support for ReAct agents.

Tools are registered by unique names with explicit descriptions and argument schemas.
The registry provides the validation and error boundary required before MCP tools are
integrated in later phases.
"""

from dataclasses import dataclass
from typing import Any, Callable


class ToolError(RuntimeError):
    """Base exception raised by tool registration or execution."""


class ToolNotFoundError(ToolError):
    """Raised when an action names an unregistered tool."""


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Describe a tool available to an agent.

    Attributes:
        name: Stable tool identifier included in model actions.
        description: Human-readable purpose used in prompts.
        handler: Synchronous callable receiving a dictionary of arguments.
    """

    name: str
    description: str
    handler: Callable[[dict[str, Any]], Any]


class ToolRegistry:
    """Register tools and safely execute validated tool actions."""

    def __init__(self) -> None:
        """Initialize an empty tool registry."""
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        """Register a tool under a unique name.

        Args:
            spec: Tool specification to register.

        Raises:
            ToolError: If the name is empty or already registered.
        """
        if not spec.name.strip():
            raise ToolError("Tool name cannot be empty")
        if spec.name in self._tools:
            raise ToolError(f"Tool '{spec.name}' is already registered")
        self._tools[spec.name] = spec

    def names(self) -> tuple[str, ...]:
        """Return registered tool names in deterministic order."""
        return tuple(sorted(self._tools))

    def describe(self) -> str:
        """Build a prompt-ready description of registered tools."""
        if not self._tools:
            return "No tools are registered."
        return "\n".join(
            f"- {name}: {spec.description}"
            for name, spec in sorted(self._tools.items())
        )

    def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        """Execute a registered tool with a dictionary of arguments.

        Args:
            name: Registered tool name.
            arguments: Tool arguments supplied by the model.

        Returns:
            Any: Tool result; the caller decides whether it is serializable.

        Raises:
            ToolNotFoundError: If the tool name is not registered.
            ToolError: If arguments are not a dictionary or execution fails.
        """
        if not isinstance(arguments, dict):
            raise ToolError("Tool arguments must be an object")
        spec = self._tools.get(name)
        if spec is None:
            raise ToolNotFoundError(f"Unknown tool: {name}")
        try:
            return spec.handler(arguments)
        except Exception as exc:
            raise ToolError(f"Tool '{name}' failed: {exc}") from exc
