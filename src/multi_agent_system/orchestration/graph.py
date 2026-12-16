"""LangGraph supervisor graph for release-readiness agent orchestration.

The graph routes work to specialist nodes, executes independent routes in parallel,
then passes accumulated findings to a final supervisor synthesis node.
"""

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from .agents import (
    DocumentationAgent,
    RepositoryAgent,
    RiskOperationsAgent,
    TestEvidenceAgent,
)
from .state import AgentFinding, ReleaseReadinessState


class ReleaseReadinessWorkflow:
    """Build and execute a routed LangGraph release-readiness workflow."""

    def __init__(self, max_agents: int = 4) -> None:
        """Initialize workflow agents and graph construction.

        Args:
            max_agents: Maximum number of specialist routes for one request.

        Raises:
            ValueError: If max_agents is outside the supported range.
        """
        if not 1 <= max_agents <= 4:
            raise ValueError("max_agents must be between 1 and 4")
        self.max_agents = max_agents
        self.agents = {
            "repository": RepositoryAgent(),
            "tests": TestEvidenceAgent(),
            "risk": RiskOperationsAgent(),
            "documentation": DocumentationAgent(),
        }
        self.graph = self._build_graph()

    def supervisor_route(self, state: ReleaseReadinessState) -> dict[str, Any]:
        """Select specialist routes from task text and evidence keys.

        Args:
            state: Current workflow state.

        Returns:
            dict[str, Any]: Routing list and initial execution trace.
        """
        task = state.get("task", "").lower()
        evidence = state.get("evidence", {})
        routes: list[str] = []

        if "repository" in task or "git" in task or "change" in task or "changed_files" in evidence:
            routes.append("repository")
        if "test" in task or "coverage" in task or "failed_tests" in evidence:
            routes.append("tests")
        if "risk" in task or "deploy" in task or "rollback" in task or "open_incidents" in evidence:
            routes.append("risk")
        if "document" in task or "release notes" in task or "release_notes_updated" in evidence:
            routes.append("documentation")

        if not routes:
            routes = ["repository", "tests", "risk", "documentation"]

        routes = routes[:self.max_agents]
        return {"routes": routes, "trace": [f"supervisor:routed:{','.join(routes)}"]}

    def route_agents(self, state: ReleaseReadinessState) -> list[Send]:
        """Fan selected specialist routes out as parallel LangGraph sends.

        Args:
            state: State containing selected routes.

        Returns:
            list[Send]: Parallel specialist graph messages.
        """
        return [
            Send(route, {"task": state.get("task", ""), "evidence": state.get("evidence", {})})
            for route in state.get("routes", [])
        ]

    def _run_specialist(self, route: str, state: dict[str, Any]) -> dict[str, Any]:
        """Execute one specialist node and return its finding update."""
        agent = self.agents[route]
        finding = agent.analyze(state.get("task", ""), state.get("evidence", {}))
        return {
            "findings": [finding],
            "trace": [f"agent:{route}:completed:{finding['status']}"],
        }

    def _repository_node(self, state: dict[str, Any]) -> dict[str, Any]:
        """Execute repository analysis."""
        return self._run_specialist("repository", state)

    def _tests_node(self, state: dict[str, Any]) -> dict[str, Any]:
        """Execute test-evidence analysis."""
        return self._run_specialist("tests", state)

    def _risk_node(self, state: dict[str, Any]) -> dict[str, Any]:
        """Execute operational-risk analysis."""
        return self._run_specialist("risk", state)

    def _documentation_node(self, state: dict[str, Any]) -> dict[str, Any]:
        """Execute release-documentation analysis."""
        return self._run_specialist("documentation", state)

    def supervisor_synthesize(self, state: ReleaseReadinessState) -> dict[str, Any]:
        """Combine specialist findings into a final release decision.

        Args:
            state: State containing specialist findings.

        Returns:
            dict[str, Any]: Final decision and trace update.
        """
        findings = state.get("findings", [])
        statuses = [finding["status"] for finding in findings]
        if "failed" in statuses:
            decision = "reject"
        elif "review" in statuses:
            decision = "review"
        else:
            decision = "approve"

        return {
            "decision": decision,
            "trace": [f"supervisor:decision:{decision}"],
        }

    def _build_graph(self):
        """Construct and compile the LangGraph workflow."""
        graph = StateGraph(ReleaseReadinessState)
        graph.add_node("supervisor", self.supervisor_route)
        graph.add_node("repository", self._repository_node)
        graph.add_node("tests", self._tests_node)
        graph.add_node("risk", self._risk_node)
        graph.add_node("documentation", self._documentation_node)
        graph.add_node("synthesize", self.supervisor_synthesize)

        graph.add_edge(START, "supervisor")
        graph.add_conditional_edges("supervisor", self.route_agents)
        graph.add_edge("repository", "synthesize")
        graph.add_edge("tests", "synthesize")
        graph.add_edge("risk", "synthesize")
        graph.add_edge("documentation", "synthesize")
        graph.add_edge("synthesize", END)
        return graph.compile()

    def run(self, task: str, evidence: dict[str, object] | None = None) -> dict[str, Any]:
        """Execute the workflow and return its final state.

        Args:
            task: Release-readiness request.
            evidence: Optional deterministic evidence map.

        Returns:
            dict[str, Any]: Final graph state.
        """
        initial: ReleaseReadinessState = {
            "task": task,
            "evidence": evidence or {},
            "findings": [],
            "trace": [],
        }
        return self.graph.invoke(initial)
