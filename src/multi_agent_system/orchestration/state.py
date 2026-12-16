"""Typed state definitions for LangGraph release-readiness orchestration.

State fields distinguish the original request, selected routes, independent agent
findings and the final supervisor decision.
"""

from typing import Annotated, TypedDict
from operator import add


class AgentFinding(TypedDict):
    """Store one evidence-based finding from a specialized agent."""

    agent: str
    status: str
    summary: str


class ReleaseReadinessState(TypedDict, total=False):
    """Represent the complete state passed through the orchestration graph.

    Attributes:
        task: Release-readiness request supplied by the user.
        evidence: Optional evidence map supplied for deterministic agent analysis.
        routes: Specialized agents selected by the supervisor.
        findings: Parallel agent findings accumulated by the graph.
        decision: Final supervisor recommendation.
        trace: Ordered workflow events for observability and tests.
    """

    task: str
    evidence: dict[str, object]
    routes: list[str]
    findings: Annotated[list[AgentFinding], add]
    decision: str
    trace: Annotated[list[str], add]
