"""Local JSON-lines execution traces and benchmark measurements.

Trace entries support routing, tool, memory and approval diagnosis while avoiding
external observability dependencies.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any


class TraceStore:
    """Write and read append-only local execution traces."""

    def __init__(self, trace_path: str | Path = ".data/traces.jsonl") -> None:
        """Initialize a JSON-lines trace file location.

        Args:
            trace_path: Local trace output path.
        """
        self.trace_path = Path(trace_path)
        self.trace_path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, event: str, **fields: Any) -> dict[str, Any]:
        """Append one structured execution event.

        Args:
            event: Stable event name.
            **fields: Event-specific data fields.

        Returns:
            dict[str, Any]: The complete written trace entry.
        """
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **fields,
        }
        with self.trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")
        return entry

    def read_events(self, limit: int = 100) -> list[dict[str, Any]]:
        """Read the latest trace entries."""
        if not self.trace_path.exists():
            return []
        lines = self.trace_path.read_text(encoding="utf-8").splitlines()
        entries: list[dict[str, Any]] = []
        for line in lines[-limit:]:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return entries
