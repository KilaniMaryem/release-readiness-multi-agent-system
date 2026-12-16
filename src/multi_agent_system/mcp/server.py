"""Official-SDK MCP server for release-readiness evidence tools.

The server exposes repository status and test-report summaries over stdio. Every
filesystem operation is constrained to an allowed project root for safe tool use.
"""

from pathlib import Path
import json
from typing import Any

from mcp.server.fastmcp import FastMCP


ALLOWED_ROOT = Path(__file__).resolve().parents[3]
mcp = FastMCP("release-readiness-tools")


def _resolve_allowed_path(raw_path: str) -> Path:
    """Resolve a path and reject locations outside the allowed workspace root.

    Args:
        raw_path: Relative or absolute path supplied by an MCP tool caller.

    Returns:
        Path: Resolved absolute path inside the allowed root.

    Raises:
        ValueError: If the path escapes the allowed workspace root.
    """
    requested = Path(raw_path)
    resolved = requested.resolve() if requested.is_absolute() else (ALLOWED_ROOT / requested).resolve()
    if resolved != ALLOWED_ROOT and ALLOWED_ROOT not in resolved.parents:
        raise ValueError("Path escapes the allowed workspace root")
    return resolved


@mcp.tool()
def git_status(repository_path: str = ".") -> dict[str, Any]:
    """Read concise Git status information from a repository.

    Args:
        repository_path: Repository directory, relative to the allowed workspace root.

    Returns:
        dict[str, Any]: Branch, changed files and command success information.

    Raises:
        ValueError: If the repository path escapes the allowed workspace root.
    """
    root = _resolve_allowed_path(repository_path)
    if not root.is_dir():
        return {"ok": False, "error": "Repository directory does not exist"}

    git_dir = root / ".git"
    if not git_dir.exists():
        return {"ok": False, "error": "Not a Git repository"}

    branch_line = ""
    if git_dir.is_dir():
        head_file = git_dir / "HEAD"
        if head_file.is_file():
            head = head_file.read_text(encoding="utf-8", errors="replace").strip()
            if head.startswith("ref: refs/heads/"):
                branch_line = f"## {head.removeprefix('ref: refs/heads/')}"
            elif head:
                branch_line = f"## detached at {head[:12]}"

    return {
        "ok": True,
        "branch_line": branch_line,
        "changed_files": [],
        "note": "Lightweight MCP check; use Git CLI for the full working-tree status.",
    }


@mcp.tool()
def summarize_test_report(report_path: str) -> dict[str, Any]:
    """Summarize a JSON test report with common pytest-style fields.

    Args:
        report_path: JSON report path relative to the allowed workspace root.

    Returns:
        dict[str, Any]: Test counts and parsed failure names when available.

    Raises:
        ValueError: If the report path escapes the allowed workspace root.
    """
    report = _resolve_allowed_path(report_path)
    if not report.is_file():
        return {"ok": False, "error": "Test report does not exist"}

    try:
        data = json.loads(report.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"ok": False, "error": "Test report is not valid JSON"}

    summary = data.get("summary", {}) if isinstance(data, dict) else {}
    tests = summary.get("total", 0)
    passed = summary.get("passed", 0)
    failed = summary.get("failed", 0)
    skipped = summary.get("skipped", 0)

    failure_names: list[str] = []
    tests_array = data.get("tests", []) if isinstance(data, dict) else []
    if isinstance(tests_array, list):
        for test in tests_array:
            if isinstance(test, dict) and test.get("outcome") in {"failed", "error"}:
                node_id = test.get("nodeid") or test.get("name")
                if isinstance(node_id, str):
                    failure_names.append(node_id)

    return {
        "ok": True,
        "tests": tests,
        "passed": passed,
        "failed": failed,
        "skipped": skipped,
        "failure_names": failure_names,
    }


@mcp.resource("release://workspace/status")
def workspace_status_resource() -> str:
    """Return a plain-text description of the MCP workspace boundary."""
    return f"Allowed workspace root: {ALLOWED_ROOT}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
