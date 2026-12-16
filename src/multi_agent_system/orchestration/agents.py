"""Specialized release-readiness agents used by LangGraph nodes.

The agents operate on supplied evidence and use deterministic rule-based analysis for
testing. The same interfaces can later delegate natural-language synthesis to Ollama.
"""

from typing import Protocol

from .state import AgentFinding


class SpecializedAgent(Protocol):
    """Define the interface implemented by release-readiness specialist agents."""

    name: str

    def analyze(self, task: str, evidence: dict[str, object]) -> AgentFinding:
        """Analyze a task and return one normalized finding.

        Args:
            task: Release-readiness request.
            evidence: Repository, test and operational evidence.

        Returns:
            AgentFinding: Specialist status and summary.
        """


class RepositoryAgent:
    """Assess source-change scope and repository evidence."""

    name = "repository"

    def analyze(self, task: str, evidence: dict[str, object]) -> AgentFinding:
        """Summarize repository risk from changed-file and commit evidence."""
        del task
        changed_files = evidence.get("changed_files", [])
        count = len(changed_files) if isinstance(changed_files, list) else 0
        status = "review" if count > 10 else "passed"
        return AgentFinding(
            agent=self.name,
            status=status,
            summary=f"Repository evidence contains {count} changed file(s).",
        )


class TestEvidenceAgent:
    """Assess test success and failure evidence."""

    name = "tests"

    def analyze(self, task: str, evidence: dict[str, object]) -> AgentFinding:
        """Reject readiness when failing tests are present."""
        del task
        failed = evidence.get("failed_tests", 0)
        skipped = evidence.get("skipped_tests", 0)
        try:
            failed_count = int(failed)
            skipped_count = int(skipped)
        except (TypeError, ValueError):
            failed_count = 1
            skipped_count = 0
        status = "failed" if failed_count > 0 else "passed"
        return AgentFinding(
            agent=self.name,
            status=status,
            summary=f"Test evidence reports {failed_count} failure(s) and {skipped_count} skip(s).",
        )


class RiskOperationsAgent:
    """Assess deployment, rollback and operational readiness."""

    name = "risk"

    def analyze(self, task: str, evidence: dict[str, object]) -> AgentFinding:
        """Require rollback evidence and flag high-risk deployment signals."""
        del task
        rollback = evidence.get("rollback_plan", False)
        has_incidents = evidence.get("open_incidents", 0)
        status = "passed" if rollback is True and has_incidents == 0 else "review"
        summary = "Rollback and operational incident evidence is complete." if status == "passed" else "Rollback or open incident evidence requires review."
        return AgentFinding(agent=self.name, status=status, summary=summary)


class DocumentationAgent:
    """Assess release-note and documentation consistency."""

    name = "documentation"

    def analyze(self, task: str, evidence: dict[str, object]) -> AgentFinding:
        """Check whether release documentation is marked complete."""
        del task
        status = "passed" if evidence.get("release_notes_updated") is True else "review"
        summary = "Release documentation is updated." if status == "passed" else "Release documentation requires review."
        return AgentFinding(agent=self.name, status=status, summary=summary)
