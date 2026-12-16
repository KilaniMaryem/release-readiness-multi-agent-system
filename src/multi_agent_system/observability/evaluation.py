"""Deterministic task, routing and trajectory evaluation.

The evaluator compares observed workflow states with expected decisions and route sets;
it never claims real benchmark quality without executed evidence.
"""

from typing import Iterable


def evaluate_decision(observed: str, expected: str) -> dict[str, object]:
    """Compare a workflow decision against an expected label."""
    correct = observed == expected
    return {"correct": correct, "observed": observed, "expected": expected}


def evaluate_routes(observed: Iterable[str], expected: Iterable[str]) -> dict[str, object]:
    """Compare route sets using precision and recall."""
    observed_set = set(observed)
    expected_set = set(expected)
    if not observed_set and not expected_set:
        precision = recall = 1.0
    else:
        intersection = observed_set & expected_set
        precision = len(intersection) / len(observed_set) if observed_set else 0.0
        recall = len(intersection) / len(expected_set) if expected_set else 0.0
    return {"precision": precision, "recall": recall, "observed": sorted(observed_set), "expected": sorted(expected_set)}


def summarize_results(results: Iterable[dict[str, object]]) -> dict[str, object]:
    """Summarize a batch of evaluation result dictionaries."""
    rows = list(results)
    total = len(rows)
    correct = sum(1 for row in rows if row.get("correct") is True)
    return {"total": total, "correct": correct, "accuracy": correct / total if total else 0.0}
