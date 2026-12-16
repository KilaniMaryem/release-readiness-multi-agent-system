"""In-process HTTP tests for the release-readiness FastAPI interface.

The tests use temporary SQLite and trace stores, avoiding external services,
network access and real model inference.
"""

from pathlib import Path
import tempfile

from fastapi.testclient import TestClient

from multi_agent_system.api.main import create_app
from multi_agent_system.memory.store import MemoryStore
from multi_agent_system.observability.trace import TraceStore


class TestPhase8Api:
    """Verify API health, assessment execution and session lifecycle."""

    def setup_method(self) -> None:
        """Create an application with isolated temporary stores."""
        self.directory = tempfile.TemporaryDirectory()
        root = Path(self.directory.name)
        self.memory = MemoryStore(root / "memory.sqlite3")
        self.traces = TraceStore(root / "traces.jsonl")
        self.client = TestClient(create_app(self.memory, self.traces))

    def teardown_method(self) -> None:
        """Remove temporary test resources."""
        self.directory.cleanup()

    def test_health_endpoint_reports_ready(self) -> None:
        """The health route should return a stable liveness response."""
        response = self.client.get("/health")

        assert response.status_code == 200
        assert response.json() == {
            "status": "ok",
            "service": "release-readiness-command-center",
        }

    def test_failed_tests_return_reject_and_persist_memory(self) -> None:
        """Failed test evidence should produce rejection and local persistence."""
        response = self.client.post(
            "/analyze",
            json={
                "session_id": "api-session",
                "task": "Assess test and deployment readiness",
                "evidence": {
                    "failed_tests": 2,
                    "rollback_plan": True,
                    "open_incidents": 0,
                    "release_notes_updated": True,
                    "changed_files": ["src/app.py"],
                },
            },
        )

        assert response.status_code == 200
        result = response.json()
        assert result["decision"] == "reject"
        assert any(finding["agent"] == "tests" for finding in result["findings"])
        assert self.memory.messages("api-session")
        assert self.memory.load_checkpoint("api-session", "release-readiness") is not None
        assert self.traces.read_events()[-1]["event"] == "api:analysis:completed"

    def test_clean_evidence_returns_approve(self) -> None:
        """Complete clean evidence should pass through the API as approval."""
        response = self.client.post(
            "/analyze",
            json={
                "session_id": "clean-session",
                "task": "Assess repository test risk and documentation",
                "evidence": {
                    "failed_tests": 0,
                    "skipped_tests": 0,
                    "rollback_plan": True,
                    "open_incidents": 0,
                    "release_notes_updated": True,
                    "changed_files": ["src/app.py"],
                },
            },
        )

        assert response.status_code == 200
        assert response.json()["decision"] == "approve"

    def test_session_delete_removes_memory(self) -> None:
        """The delete route should remove memory for the requested session."""
        self.memory.add_message("delete-api", "user", "private task")

        response = self.client.delete("/sessions/delete-api")

        assert response.status_code == 204
        assert self.memory.messages("delete-api") == []

    def test_invalid_request_is_rejected(self) -> None:
        """Malformed requests should fail through FastAPI validation."""
        response = self.client.post("/analyze", json={"task": ""})

        assert response.status_code == 422
