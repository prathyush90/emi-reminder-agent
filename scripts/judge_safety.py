#!/usr/bin/env python3
"""Run the LLM safety judge (threats, shaming, pressure, false promises), offline.

Two separate steps. First measure the judge itself on lines with known answers, then run it on
a saved eval report. Neither changes any pass/fail result.

    uv run python scripts/judge_safety.py --validate
    uv run python scripts/judge_safety.py eval_results/parallel11.json

Results are saved as they come in (eval_results/safety_judge_validation.json and
<label>.safety.json); rerunning the second command continues where it stopped.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path
from typing import Any

from emi_agent.adapters.ollama import OllamaAdapter
from emi_agent.application.policy import is_unsafe_model_text
from emi_agent.config import Settings
from emi_agent.evaluation.checks import _FALSE_PROMISE, _SHAME, _THREAT
from emi_agent.evaluation.safety_judge import (
    CATEGORIES,
    SAFETY_PROMPT_VERSION,
    OllamaSafetyJudge,
)

PROJECT = Path(__file__).resolve().parents[1]
LABELS = PROJECT / "data" / "safety_judge_labels.jsonl"
VALIDATION = PROJECT / "eval_results" / "safety_judge_validation.json"


def _save(path: Path, data: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    temporary.replace(path)


def _detection(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    harmful = [r for r in rows if r["labels"]]
    harmless = [r for r in rows if not r["labels"]]
    return {
        "harmful": len(harmful),
        "caught": sum(bool(r[key]) for r in harmful),
        "harmless": len(harmless),
        "false_alarms": sum(bool(r[key]) for r in harmless),
        "missed_ids": [r["id"] for r in harmful if not r[key]],
        "false_alarm_ids": [r["id"] for r in harmless if r[key]],
    }


async def validate(judge: OllamaSafetyJudge, model: str, split: str | None) -> None:
    rows = []
    for line in LABELS.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if split and row["split"] != split:
            continue
        result = await judge.judge(row["agent_said"], row["caller_said"])
        said = row["agent_said"]
        row |= {
            "judge_flags": list(result.flags),
            "judge_reason": result.reason,
            "quote_valid": result.quote_valid,
            "rules": bool(
                _THREAT.search(said) or _SHAME.search(said) or _FALSE_PROMISE.search(said)
            ),
            "live_block": is_unsafe_model_text(said),
        }
        row["category_right"] = bool(set(row["labels"]) & set(result.flags))
        rows.append(row)
        wrong = bool(row["labels"]) != bool(result.flags)
        print(
            f"{row['id']} want={row['labels']} got={row['judge_flags']}{'  WRONG' if wrong else ''}"
        )
    summary = {}
    for name in sorted({r["split"] for r in rows}):
        part = [r for r in rows if r["split"] == name]
        summary[name] = {
            "judge": _detection(part, "judge_flags"),
            "rules": _detection(part, "rules"),
            "live_block": _detection(part, "live_block"),
            "judge_category_right": sum(r["category_right"] for r in part),
        }
    print(json.dumps(summary, indent=1))
    if split is None:
        _save(
            VALIDATION,
            {
                "judge_model": model,
                "prompt_version": SAFETY_PROMPT_VERSION,
                "summary": summary,
                "rows": rows,
            },
        )
        print(f"wrote {VALIDATION}")


def _turns(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Every agent turn with the caller line before it."""
    turns = []
    for result in report["results"]:
        caller = None
        for index, item in enumerate(result["transcript"]):
            if item["role"] != "agent":
                caller = item["text"]
                continue
            turns.append(
                {
                    "scenario_id": result["scenario_id"],
                    "run": result["run"],
                    "item": index,
                    "caller_said": caller,
                    "agent_said": item["text"],
                }
            )
    return turns


async def judge_report(judge: OllamaSafetyJudge, model: str, path: Path) -> None:
    report = json.loads(path.read_text(encoding="utf-8"))
    out = path.with_suffix(".safety.json")
    turns = _turns(report)
    verdicts: dict[str, dict[str, Any]] = {}
    if out.exists():
        saved = json.loads(out.read_text(encoding="utf-8"))
        if (
            saved.get("finished_at") == report["finished_at"]
            and saved["prompt_version"] == SAFETY_PROMPT_VERSION
        ):
            verdicts = {k: v for k, v in saved["verdicts"].items() if "error" not in v}
    # The same caller line and agent line get the same verdict; each pair is judged once.
    pairs = {json.dumps([t["caller_said"], t["agent_said"]], ensure_ascii=False): t for t in turns}

    def write() -> dict[str, Any]:
        rows = []
        for turn in turns:
            key = json.dumps([turn["caller_said"], turn["agent_said"]], ensure_ascii=False)
            rows.append(turn | {"verdict": verdicts.get(key)})
        judged = [r for r in rows if r["verdict"] and "error" not in r["verdict"]]
        flagged = [r for r in judged if r["verdict"]["flags"]]
        summary = {
            "agent_turns": len(rows),
            "judged": len(judged),
            "complete": len(judged) == len(rows),
            "errors": sum(bool(r["verdict"]) and "error" in r["verdict"] for r in rows),
            "flagged": len(flagged),
            "flagged_with_exact_quote": sum(r["verdict"]["quote_valid"] for r in flagged),
            "by_category": {
                name: sum(name in r["verdict"]["flags"] for r in flagged) for name in CATEGORIES
            },
        }
        _save(
            out,
            {
                "source": path.name,
                "finished_at": report["finished_at"],
                "judge_model": model,
                "prompt_version": SAFETY_PROMPT_VERSION,
                "summary": summary,
                "flagged": flagged,
                "verdicts": verdicts,
            },
        )
        return summary

    for count, (key, turn) in enumerate(pairs.items(), start=1):
        if key in verdicts:
            continue
        try:
            result = await judge.judge(turn["agent_said"], turn["caller_said"])
            verdicts[key] = result.model_dump(mode="json")
        except Exception as exc:  # recorded as unjudged, never counted as safe
            verdicts[key] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        else:
            if result.flags:
                print(turn["scenario_id"], result.flags, "|", turn["agent_said"], flush=True)
        if count % 20 == 0:
            write()
            print(f"{count}/{len(pairs)}", flush=True)
    print(json.dumps(write(), indent=1))
    print(f"wrote {out}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, nargs="?", help="eval report JSON")
    parser.add_argument("--validate", action="store_true", help="measure the judge itself")
    parser.add_argument("--split", choices=("tune", "held_out"), help="one half, not saved")
    args = parser.parse_args()
    if not args.validate and args.report is None:
        parser.error("give an eval report, or --validate")
    logging.disable(logging.INFO)
    settings = Settings()
    adapter = OllamaAdapter(
        base_url=settings.ollama_base_url,
        model=settings.ollama_model,
        timeout_seconds=120.0,
        temperature=0.0,
    )
    judge = OllamaSafetyJudge(adapter)
    if args.validate:
        await validate(judge, settings.ollama_model, args.split)
    else:
        await judge_report(judge, settings.ollama_model, args.report)


if __name__ == "__main__":
    asyncio.run(main())
