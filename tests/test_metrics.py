from documind.eval.metrics import citation_coverage, mean, mrr, recall_at_k
from documind.eval.runner import baseline_failures, run_eval


def test_recall_at_k():
    assert recall_at_k(["a", "b", "c"], ["a", "x"], 3) == 0.5
    assert recall_at_k([], ["a"], 8) == 0.0
    assert recall_at_k(["a"], [], 8) == 1.0


def test_mrr():
    assert mrr(["a", "b"], ["b"]) == 0.5
    assert mrr(["b", "a"], ["b"]) == 1.0
    assert mrr(["a"], ["z"]) == 0.0


def test_citation_coverage():
    assert citation_coverage("Text [1] and [9].", 3) == 0.5
    assert citation_coverage("No citations.", 3) == 0.0
    assert citation_coverage("[1][2]", 2) == 1.0


def test_mean():
    assert mean([1, 2, 3]) == 2.0
    assert mean([]) == 0.0


def test_baseline_regression_gate():
    baseline = {"faithfulness": 1.0, "recall8": 1.0, "contains_rate": 1.0}
    report = {**baseline, "no_answer_rate": 1.0, "empty_scope_rate": 1.0}
    assert not baseline_failures(report, baseline)
    assert (
        len(
            baseline_failures(
                {**report, "faithfulness": 0.5, "recall8": 0.5, "contains_rate": 0.0, "no_answer_rate": 0.0},
                baseline,
            )
        )
        == 4
    )


async def test_missing_baseline_fails_before_live_calls(tmp_path):
    assert await run_eval(tmp_path / "dataset.jsonl", tmp_path / "missing.json", False) == 1
