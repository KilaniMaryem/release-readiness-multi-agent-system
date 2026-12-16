"""Model Context Protocol integration for release-readiness tools.

This package contains an official-SDK MCP server and client used for repository and
test-evidence tool discovery and invocation.
"""

from .client import MCPToolClient

__all__ = ["MCPToolClient"]
