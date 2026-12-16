"""Official-SDK MCP client adapter for repository and test tools.

The client discovers tools and invokes them over stdio. It normalizes common MCP
text and structured results into plain Python values for agent workflows.
"""

from contextlib import asynccontextmanager
from datetime import timedelta
import sys
from typing import Any, AsyncIterator

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class MCPToolClient:
    """Manage one MCP stdio server session and expose discovery and invocation."""

    def __init__(
        self,
        server_script: str,
        python_executable: str | None = None,
        timeout_seconds: float = 30.0,
    ) -> None:
        """Initialize stdio server launch parameters.

        Args:
            server_script: Path to the MCP server Python module or script.
            python_executable: Optional interpreter path; defaults to the current interpreter.
            timeout_seconds: Timeout retained for future session operations.
        """
        del timeout_seconds
        self.server_parameters = StdioServerParameters(
            command=python_executable or sys.executable,
            args=[server_script],
        )

    @asynccontextmanager
    async def session(self) -> AsyncIterator[ClientSession]:
        """Open and initialize an MCP session over stdio.

        Yields:
            ClientSession: Initialized official-SDK client session.
        """
        async with stdio_client(self.server_parameters) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                yield session

    async def list_tools(self) -> list[dict[str, Any]]:
        """Discover tools exposed by the MCP server.

        Returns:
            list[dict[str, Any]]: Tool names and descriptions.
        """
        async with self.session() as session:
            result = await session.list_tools()
            return [
                {
                    "name": tool.name,
                    "description": tool.description or "",
                    "input_schema": tool.inputSchema,
                }
                for tool in result.tools
            ]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Invoke a named MCP tool and normalize its result.

        Args:
            name: MCP tool name.
            arguments: Validated-by-server tool argument object.

        Returns:
            dict[str, Any]: Structured result or normalized text/error details.

        Raises:
            RuntimeError: If MCP invocation fails unexpectedly.
        """
        async with self.session() as session:
            try:
                result = await session.call_tool(
                    name,
                    arguments,
                    read_timeout_seconds=timedelta(seconds=15),
                )
            except Exception as exc:
                raise RuntimeError(f"MCP tool invocation failed: {exc}") from exc

            if result.structuredContent:
                return dict(result.structuredContent)

            text_parts: list[str] = []
            for item in result.content:
                text = getattr(item, "text", None)
                if isinstance(text, str):
                    text_parts.append(text)

            return {
                "ok": not result.isError,
                "text": "\n".join(text_parts),
            }
