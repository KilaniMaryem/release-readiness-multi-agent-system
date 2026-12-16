"""Unit tests for LangGraph supervisor and specialist routing.

These tests use deterministic evidence and mock-free specialist rules; no Ollama,
network service or MCP process is required.
"""

from pathlib import Path
import sys
import unittest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from multi_agent_system.orchestration.graph import ReleaseReadinessWorkflow


class ReleaseReadinessWorkflowTests(unittest.TestCase):
    """Verify supervisor routing, parallel findings and stopping decisions."""

    def test_failed_tests_produce_reject_decision(self) -> None:
        """Any failed-test finding should override approving evidence."""
        workflow = ReleaseReadinessWorkflow()

        result = workflow.run(
            "Assess test evidence before deployment",
            {
                "failed_tests": 2,
                "rollback_plan": True,
                "open_incidents": 0,
                "release_notes_updated": True,
                "changed_files": [],
            },
        )

        self.assertEqual(result["decision"], "reject")
        findings = {finding["agent"]: finding for finding in result["findings"]}
        self.assertEqual(findings["tests"]["status"], "failed")

    def test_clean_evidence_produces_approve_decision(self) -> None:
        """Complete evidence with no failures or reviews should approve."""
        workflow = ReleaseReadinessWorkflow()

        result = workflow.run(
            "Assess repository test risk and documentation",
            {
                "failed_tests": 0,
                "skipped_tests": 0,
                "rollback_plan": True,
                "open_incidents": 0,
                "release_notes_updated": True,
                "changed_files": ["src/app.py"],
            },
        )

        self.assertEqual(result["decision"], "approve")
        self.assertGreaterEqual(len(result["findings"]), 1)

    def test_missing_evidence_produces_review_decision(self) -> None:
        """Incomplete operational or documentation evidence should require review."""
        workflow = ReleaseReadinessWorkflow()

        result = workflow.run(
            "Assess deployment risk",
            {"rollback_plan": False, "open_incidents": 1},
        )

        self.assertEqual(result["decision"], "review")

    def test_supervisor_limits_agent_routes(self) -> None:
        """The maximum-agent setting should bound specialist fan-out."""
        workflow = ReleaseReadinessWorkflow(max_agents=2)

        result = workflow.run("Assess repository and test readiness", {})

        self.assertLessEqual(len(result["routes"]), 2)

    def test_invalid_max_agents_is_rejected(self) -> None:
        """A workflow should not accept nonsensical route limits."""
        with self.assertRaises(ValueError):
            ReleaseReadinessWorkflow(max_agents=0)


if __name__ == "__main__":
    unittest.main()
