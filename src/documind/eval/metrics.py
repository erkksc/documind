"""Retrieval and citation metrics used by the evaluation harness."""

import re


def recall_at_k(retrieved_ids: list[str], expected_ids: list[str], k: int) -> float:
    if not expected_ids:
        return 1.0
    top = set(retrieved_ids[:k])
    return len(top & set(expected_ids)) / len(set(expected_ids))


def mrr(retrieved_ids: list[str], expected_ids: list[str]) -> float:
    expected = set(expected_ids)
    for i, rid in enumerate(retrieved_ids, start=1):
        if rid in expected:
            return 1.0 / i
    return 0.0


def citation_coverage(answer: str, n_chunks: int) -> float:
    """Fraction of citation markers that reference existing chunks (1..n_chunks)."""
    used = {int(x) for x in re.findall(r"\[(\d+)\]", answer)}
    if not used:
        return 0.0
    valid = {n for n in used if 1 <= n <= n_chunks}
    return len(valid) / len(used)


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
