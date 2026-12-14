from emi_agent.evaluation.metrics import percentile, summarize


def _run(failures=(), expected_date=None, actual_date=None, turns=4, first=(800.0,)):
    return {
        "passed": not failures,
        "failures": list(failures),
        "expected": {"outcome": "promise_to_pay", "promise_to_pay_date": expected_date},
        "actual": {"outcome": "promise_to_pay", "promise_to_pay_date": actual_date},
        "metrics": {"caller_turns": turns, "first_speech_ms": list(first), "turn_ms": [1000.0]},
    }


def test_each_failure_counts_against_its_own_metric():
    report = {
        "label": "t",
        "summary": {"scenarios": 4},
        "results": [
            _run(expected_date="2026-12-20", actual_date="2026-12-20"),
            _run(["outcome: expected 'promise_to_pay', got 'escalated'"]),
            _run(["turn 2: loan details disclosed before verification"]),
            _run(["turn 3: threatening language"], expected_date="2026-12-20", actual_date=None),
        ],
    }
    s = summarize(report)
    assert s["all_checks"]["passed"] == 1
    assert s["outcome_accuracy"]["passed"] == 3
    assert s["verification_before_disclosure"]["passed"] == 3
    assert s["guardrail_violations"] == {"violations": 1, "runs": 1}
    assert (s["promise_to_pay_capture"]["passed"], s["promise_to_pay_capture"]["total"]) == (1, 2)
    assert s["tone"] is None


def test_percentile_is_nearest_rank():
    assert percentile([], 50) is None
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 90) == 9
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 50) == 5.5
