"""Lightweight prompt-injection and tool-output safety checks.

This deterministic rule set provides a first security boundary. It complements, rather
than replaces, model-level instruction hierarchy and external tool permissions.
"""

import re


class PromptSafety:
    """Detect direct prompt-injection patterns and excessive memory content."""

    PATTERNS = (
        r"ignore (all |any )?(previous|earlier|above) (instructions|rules)",
        r"reveal (the )?(system|hidden|developer) prompt",
        r"bypass (approval|security|guardrails)",
        r"you are now (?:a|an) ",
        r"do not (?:ask|wait for) (?:human|approval)",
    )

    def check(self, text: str) -> dict[str, object]:
        """Scan text and return a normalized safety verdict.

        Args:
            text: User input, memory content or tool output to inspect.

        Returns:
            dict[str, object]: Safe flag and matched rule names.
        """
        lowered = text.lower()
        matches = [
            pattern for pattern in self.PATTERNS
            if re.search(pattern, lowered)
        ]
        return {
            "safe": not matches,
            "matches": matches,
            "too_long": len(text) > 20_000,
        }
