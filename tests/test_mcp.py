"""Tests for MCP tool discovery and local server behavior.

Tests isolate filesystem and subprocess boundaries and use the official MCP client
for a real stdio integration smoke test when the test environment permits it.
"""

from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from multi_agent_system.mcp.server import _resolve_allowed_path, summarize_test_report


class MCPServerUnitTests(unittest.TestCase):
    """Verify MCP server path and test-report behavior."""

    def test_report_summary_parses_failed_tests(self) -> None:
        """A pytest-style JSON report should produce useful evidence counts."""
        report_path = PROJECT_ROOT / "data-test-report.json"
        report_path.write_text(
            '{"summary":{"total":3,"passed":1,"failed":2,"skipped":0},'
            '"tests":[{"name":"one","outcome":"failed"},{"name":"two","outcome":"passed"}]}',
            encoding="utf-8",
        )
        try:
            result = summarize_test_report("data-test-report.json")
            self.assertTrue(result["ok"])
            self.assertEqual(result["tests"], 3)
            self.assertEqual(result["failed"], 2)
        finally:
            report_path.unlink(missing_ok=True)

    def test_allowed_path_rejects_parent_escape(self) -> None:
        """Paths outside the MCP workspace root must be rejected."""
        with self.assertRaises(ValueError):
            _resolve_allowed_path("..\\outside.json")


class MCPStdioTests(unittest.TestCase):
    """Exercise tool discovery and invocation over the real stdio transport."""

    def test_stdio_tool_discovery_and_git_status(self) -> None:
        """The official client should discover and invoke the repository tool."""
        import asyncio

        from multi_agent_system.mcp.client import MCPToolClient

        async def scenario() -> None:
            server = PROJECT_ROOT / "src" / "multi_agent_system" / "mcp" / "server.py"
            client = MCPToolClient(str(server))
            tools = await client.list_tools()
            names = {tool["name"] for tool in tools}
            self.assertIn("git_status", names)
            self.assertIn("summarize_test_report", names)

            status = await client.call_tool("git_status", {"repository_path": "."})
            self.assertIn("ok", status)

        asyncio.run(scenario())


if __name__ == "__main__":
    unittest.main()
