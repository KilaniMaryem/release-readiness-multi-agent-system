"""Security boundaries for tools and human approval.

This package contains prompt-injection detection, sensitive-action classification and
explicit approval token handling for irreversible release operations.
"""

from .approval import ApprovalGate
from .prompt_safety import PromptSafety

__all__ = ["ApprovalGate", "PromptSafety"]
