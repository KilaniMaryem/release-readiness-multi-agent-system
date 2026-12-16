"""Local execution tracing and benchmark metrics.

The package records JSON-lines traces, task outcomes and latency measurements without
sending project evidence to an external telemetry service.
"""

from .trace import TraceStore

__all__ = ["TraceStore"]
