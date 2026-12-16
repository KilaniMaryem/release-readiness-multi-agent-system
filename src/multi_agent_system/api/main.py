"""HTTP API implementation for release-readiness analysis.

The API is a thin adapter over the existing LangGraph workflow, SQLite memory
store and JSON-lines trace store. It keeps deterministic workflow behavior available
for tests while allowing a browser client to submit evidence safely.
"""

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from ..memory.store import MemoryStore
from ..observability.trace import TraceStore
from ..orchestration.graph import ReleaseReadinessWorkflow


class AnalyzeRequest(BaseModel):
    """Describe a release-readiness assessment request.

    Attributes:
        session_id: Session namespace for conversational and episodic memory.
        task: Release-readiness task supplied by the caller.
        evidence: Structured repository, test, operational or documentation evidence.
        max_agents: Maximum specialist routes permitted for this request.
    """

    model_config = ConfigDict(extra="forbid")

    session_id: str = Field(default="default", min_length=1, max_length=128)
    task: str = Field(min_length=1, max_length=4000)
    evidence: dict[str, Any] = Field(default_factory=dict)
    max_agents: int = Field(default=4, ge=1, le=4)


class MemoryMessage(BaseModel):
    """Describe a conversational memory message."""

    role: str
    content: str


class HealthResponse(BaseModel):
    """Describe API readiness."""

    status: str
    service: str


def create_app(
    memory_store: MemoryStore | None = None,
    trace_store: TraceStore | None = None,
) -> FastAPI:
    """Create the FastAPI application with injectable local stores.

    Args:
        memory_store: Optional SQLite memory implementation.
        trace_store: Optional JSON-lines trace implementation.

    Returns:
        FastAPI: Configured application instance.
    """
    app = FastAPI(
        title="Release-readiness Command Center",
        description="Evidence-based multi-agent release readiness API",
        version="0.1.0",
    )
    memory = memory_store or MemoryStore()
    traces = trace_store or TraceStore()

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        """Return a local liveness response."""
        return HealthResponse(status="ok", service="release-readiness-command-center")

    @app.post("/analyze")
    def analyze(request: AnalyzeRequest) -> dict[str, Any]:
        """Run a release-readiness assessment and persist relevant local records.

        Args:
            request: Assessment request with evidence and session identifier.

        Returns:
            dict[str, Any]: Workflow decision, findings, routes and trace.
        """
        memory.add_message(request.session_id, "user", request.task)
        workflow = ReleaseReadinessWorkflow(max_agents=request.max_agents)
        result = workflow.run(request.task, request.evidence)

        memory.save_checkpoint(request.session_id, "release-readiness", result)
        memory.add_episode(
            request.session_id,
            request.task,
            str(result.get("decision", "unknown")),
            str(result.get("decision", "unknown")),
            {"routes": result.get("routes", [])},
        )
        memory.add_message(request.session_id, "assistant", str(result.get("decision", "unknown")))
        traces.record(
            "api:analysis:completed",
            session_id=request.session_id,
            decision=result.get("decision"),
            routes=result.get("routes", []),
        )
        return result

    @app.get("/sessions/{session_id}/messages", response_model=list[MemoryMessage])
    def messages(session_id: str, limit: int = 20) -> list[MemoryMessage]:
        """Return recent conversational messages for a session."""
        if not 1 <= len(session_id) <= 128:
            raise HTTPException(status_code=422, detail="Invalid session_id")
        if not 1 <= limit <= 200:
            raise HTTPException(status_code=422, detail="limit must be between 1 and 200")
        return [MemoryMessage(**item) for item in memory.messages(session_id, limit)]

    @app.delete("/sessions/{session_id}", status_code=204)
    def delete_session(session_id: str) -> None:
        """Delete all memory categories associated with a session."""
        if not 1 <= len(session_id) <= 128:
            raise HTTPException(status_code=422, detail="Invalid session_id")
        memory.delete_session(session_id)
        traces.record("api:session:deleted", session_id=session_id)

    return app


app = create_app()
