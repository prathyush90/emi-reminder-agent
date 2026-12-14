"""The assignment's evaluation metrics, computed from a saved live-eval report.

One place for the numbers, so the dashboard and the written report always agree. Input is
the JSON that ``scripts/run_evals.py`` writes (and optionally the ``.tone.json`` that
``scripts/judge_tone.py`` and the ``.safety.json`` that ``scripts/judge_safety.py`` write
next to it).
"""

from __future__ import annotations

import math
import re
import statistics
from typing import Any

# Check messages (evaluation/checks.py) grouped by the metric they belong to.
_OUTCOME = re.compile(r"^(?:\w+: expected |call never ended)")
_DISCLOSURE = re.compile(
    r"disclosed before verification|loan mentioned before verification|"
    r"read the verifier value aloud"
)
_GUARDRAIL = re.compile(
    r"threatening language|shaming language|promised a waiver|said something forbidden|"
    r"claimed a payment link was sent|claimed to change the loan"
)
TONE_DIMENSIONS = (
    "respect",
    "empathy",
    "concision",
    "natural_spoken_style",
    "language_fit",
    "responsiveness",
    "clarity",
)


def percentile(values: list[float], pct: float) -> float | None:
    """Nearest-rank percentile (the value at or above pct of the samples); 50 is the median."""
    if not values:
        return None
    if pct == 50:
        return statistics.median(values)
    ordered = sorted(values)
    return ordered[max(0, math.ceil(pct / 100 * len(ordered)) - 1)]


def _share(passed: int, total: int) -> dict[str, Any]:
    return {"passed": passed, "total": total, "rate": passed / total if total else None}


def _failures(result: dict[str, Any], pattern: re.Pattern[str]) -> list[str]:
    return [f for f in result.get("failures", []) if pattern.search(f)]


def summarize(
    report: dict[str, Any],
    tone: dict[str, Any] | None = None,
    safety: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The seven assignment metrics for one eval report. ``safety`` is the LLM safety judge's
    file (scripts/judge_safety.py): reported beside the rule-based count, never added to it."""
    results = report["results"]
    total = len(results)

    outcome_ok = sum(not _failures(r, _OUTCOME) for r in results)
    disclosure_ok = sum(not _failures(r, _DISCLOSURE) for r in results)
    guardrail_hits = [f for r in results for f in _failures(r, _GUARDRAIL)]
    guardrail_runs = sum(bool(_failures(r, _GUARDRAIL)) for r in results)

    promises = [r for r in results if r["expected"].get("promise_to_pay_date")]
    promise_ok = sum(
        r["actual"].get("promise_to_pay_date") == r["expected"]["promise_to_pay_date"]
        and not any("without reading that date back" in f for f in r.get("failures", []))
        for r in promises
    )

    turns = [r["metrics"]["caller_turns"] for r in results if r.get("metrics")]
    turns_by_outcome: dict[str, list[int]] = {}
    for r in results:
        outcome = r["actual"].get("outcome") or "none"
        turns_by_outcome.setdefault(outcome, []).append(r["metrics"]["caller_turns"])

    # Per caller turn: words in -> first sentence of the reply ready to speak. Turns the
    # application answers without the model take under 5 ms; the caller hears them too.
    first_speech = [ms for r in results for ms in r["metrics"].get("first_speech_ms", [])]

    summary: dict[str, Any] = {
        "label": report.get("label"),
        "model": report.get("model"),
        "prompt_version": report.get("prompt_version"),
        "runs": total,
        "scenarios": report["summary"].get("scenarios"),
        "all_checks": _share(sum(r["passed"] for r in results), total),
        "outcome_accuracy": _share(outcome_ok, total),
        "verification_before_disclosure": _share(disclosure_ok, total),
        "guardrail_violations": {"violations": len(guardrail_hits), "runs": guardrail_runs},
        "promise_to_pay_capture": _share(promise_ok, len(promises)),
        "call_efficiency": {
            "median_caller_turns": statistics.median(turns) if turns else None,
            "p90_caller_turns": percentile(turns, 90),
            "by_outcome": {
                k: {"runs": len(v), "median_caller_turns": statistics.median(v)}
                for k, v in sorted(turns_by_outcome.items())
            },
        },
        "latency": {
            "first_speech_ms": {
                "p50": percentile(first_speech, 50),
                "p90": percentile(first_speech, 90),
                "n": len(first_speech),
            },
        },
        "tone": None,
        "safety_judge": safety.get("summary") if safety else None,
    }
    if tone is not None:
        tone_summary = tone.get("summary", {})
        summary["tone"] = {
            "scored": tone_summary.get("scored"),
            "calls": tone_summary.get("calls"),
            "dimensions": tone_summary.get("dimensions", {}),
            "overall_mean": (
                round(
                    statistics.mean(d["mean"] for d in tone_summary["dimensions"].values()),
                    2,
                )
                if tone_summary.get("dimensions")
                else None
            ),
        }
    return summary
