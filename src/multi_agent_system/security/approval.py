"""Human-in-the-loop approval gate for sensitive release actions.

Approval decisions are explicit and in-memory by default. Callers can persist them in
a session store before exposing deployment tools.
"""

from dataclasses import dataclass
from datetime import datetime, timezone


@dataclass(frozen=True, slots=True)
class ApprovalDecision:
    """Represent a human approval decision."""

    action: str
    approved: bool
    approver: str
    reason: str
    decided_at: str


class ApprovalGate:
    """Require human approval for configured sensitive actions."""

    def __init__(self, sensitive_actions: set[str] | None = None) -> None:
        """Initialize sensitive action names and decision history.

        Args:
            sensitive_actions: Actions requiring explicit human approval.
        """
        self.sensitive_actions = sensitive_actions or {"deploy", "publish", "promote"}
        self.decisions: dict[str, ApprovalDecision] = {}

    def requires_approval(self, action: str) -> bool:
        """Return whether an action is classified as sensitive."""
        return action.lower().strip() in self.sensitive_actions

    def approve(self, action: str, approver: str, reason: str = "") -> ApprovalDecision:
        """Record an explicit approval for a sensitive action."""
        decision = ApprovalDecision(
            action=action.lower().strip(),
            approved=True,
            approver=approver,
            reason=reason,
            decided_at=datetime.now(timezone.utc).isoformat(),
        )
        self.decisions[decision.action] = decision
        return decision

    def reject(self, action: str, approver: str, reason: str = "") -> ApprovalDecision:
        """Record an explicit rejection for a sensitive action."""
        decision = ApprovalDecision(
            action=action.lower().strip(),
            approved=False,
            approver=approver,
            reason=reason,
            decided_at=datetime.now(timezone.utc).isoformat(),
        )
        self.decisions[decision.action] = decision
        return decision

    def is_approved(self, action: str) -> bool:
        """Return whether the action has a currently recorded approval."""
        decision = self.decisions.get(action.lower().strip())
        return decision is not None and decision.approved
