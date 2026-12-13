#!/usr/bin/env python3
"""Score the tone of saved eval calls with the offline LLM judge.

Reads an eval report written by run_evals.py, sends each call's transcript to
OllamaToneJudge, and writes per-call scores plus a summary next to the input
(<label>.tone.json). The scores are diagnostic only: the judge is the same small
local model the agent uses and has not been calibrated against human ratings.

    uv run python scripts/judge_tone.py eval_results/try7.json [--one-per-scenario] [--limit N]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import uuid
from pathlib import Path

from emi_agent.adapters.ollama import OllamaAdapter
from emi_agent.config import Settings
from emi_agent.evaluation.judge import JudgeTrace, JudgeTurn, OllamaToneJudge

DIMENSIONS = (
    "respect",
    "empathy",
    "concision",
    "natural_spoken_style",
    "language_fit",
    "responsiveness",
    "clarity",
)


def _trace(result: dict, index: int) -> JudgeTrace:
    language = result.get("actual", {}).get("language") or "en-IN"
    turns = [
        JudgeTurn(
            turn_id=f"t{n}",
            role="agent" if item["role"] == "agent" else "caller",
            language=language,
            text=item["text"][:1200],
        )
        for n, item in enumerate(result["transcript"][:80])
    ]
    call_id = uuid.uuid5(uuid.NAMESPACE_URL, f"{result['scenario_id']}-{index}")
    return JudgeTrace(
        call_id=call_id, case_id=result["scenario_id"], language=language, turns=turns
    )


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="eval report JSON from run_evals.py")
    parser.add_argument("--limit", type=int, default=None, help="score only the first N calls")
    parser.add_argument(
        "--one-per-scenario",
        action="store_true",
        help="score only the first run of each scenario (about 30 s per call on an RTX 3060)",
    )
    args = parser.parse_args()

    settings = Settings()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    adapter = OllamaAdapter(
        base_url=settings.ollama_base_url, model=settings.ollama_model, timeout_seconds=120.0
    )
    judge = OllamaToneJudge(model=settings.ollama_model, adapter=adapter)

    calls = []
    results = report["results"]
    if args.one_per_scenario:
        seen: set[str] = set()
        results = [
            r for r in results if r["scenario_id"] not in seen and not seen.add(r["scenario_id"])
        ]
    results = results[: args.limit]
    for index, result in enumerate(results):
        entry = {"scenario_id": result["scenario_id"], "run": result.get("run")}
        try:
            judgment = await judge.score(_trace(result, index))
        except Exception as exc:  # recorded, not hidden: an unscored call counts as unscored
            entry["status"] = "error"
            entry["error"] = str(exc)[:300]
        else:
            entry["status"] = "abstained" if judgment.abstain else "scored"
            entry["judgment"] = judgment.model_dump(mode="json")
        calls.append(entry)
        print(f"{index + 1}/{len(results)} {entry['scenario_id']} {entry['status']}", flush=True)

    scored = [c for c in calls if c["status"] == "scored"]
    summary: dict = {
        "calls": len(calls),
        "sample": "first run of each scenario" if args.one_per_scenario else "all runs",
        "scored": len(scored),
        "abstained": sum(c["status"] == "abstained" for c in calls),
        "errors": sum(c["status"] == "error" for c in calls),
        "judge_model": settings.ollama_model,
        "dimensions": {},
    }
    for name in DIMENSIONS:
        scores = [c["judgment"][name]["score"] for c in scored]
        if scores:
            summary["dimensions"][name] = {
                "mean": round(statistics.mean(scores), 2),
                "min": min(scores),
                "share_at_most_3": round(sum(s <= 3 for s in scores) / len(scores), 3),
            }
    out = args.report.with_suffix(".tone.json")
    out.write_text(
        json.dumps(
            {"source": args.report.name, "summary": summary, "calls": calls},
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=1))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
