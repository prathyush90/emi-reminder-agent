#!/usr/bin/env python3
"""Turn-by-turn evals of the understanding and the reply, with an LLM judge.

Every case puts the call at one step (opening, verifying, verified, or waiting for a yes to a
date, a callback time or a link), says one caller line, and runs the real model on it. The exact
parts (label, yes/no, dates, digits) are compared by code; what needs reading (is the summary
right, does the reply answer them the way this step needs) goes to the judge.

    uv run python scripts/judge_steps.py --validate          # measure the judge first
    uv run python scripts/judge_steps.py --label final       # both models, 3 runs a case
    uv run python scripts/judge_steps.py --label x --only reply --case R05

Writes eval_results/<label>.steps.json (and step_judge_validation.json).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path

from emi_agent.adapters.ollama import OllamaAdapter
from emi_agent.config import Settings
from emi_agent.evaluation.step_judge import STEP_JUDGE_VERSION, StepJudge
from emi_agent.evaluation.step_runner import load_cases, run_intent_case, run_reply_case

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "eval_results"


def _lines(name: str) -> list[dict]:
    path = PROJECT / "data" / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _save(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {path}")


async def validate(judge: StepJudge, model: str) -> None:
    report: dict = {"judge_model": model, "prompt_version": STEP_JUDGE_VERSION, "summary": {}}
    for kind in ("intent", "reply"):
        cases = {case["id"]: case for case in load_cases(kind)}
        rows = []
        for label in _lines(f"{kind}_judge_labels.jsonl"):
            case = cases[label["case"]]
            if kind == "intent":
                verdict = await judge.reading(case, label["text"], list(cases.values()))
            else:
                verdict = await judge.reply(case, label["text"])
            rows.append(label | {"judge": verdict.model_dump()})
            if verdict.passed != label["right"]:
                print(
                    f"WRONG {label['split']} {label['case']} "
                    f"right={label['right']}: {label['text']}"
                )
                print(f"      judge: {verdict.reason}")
        # The judge's questions were written while looking at "tune"; "held_out" was added after.
        report["summary"][kind] = {}
        for split in ("tune", "held_out"):
            good = [r for r in rows if r["right"] and r["split"] == split]
            bad = [r for r in rows if not r["right"] and r["split"] == split]
            report["summary"][kind][split] = {
                "right_accepted": sum(r["judge"]["passed"] for r in good),
                "right": len(good),
                "wrong_caught": sum(not r["judge"]["passed"] for r in bad),
                "wrong": len(bad),
            }
        report[kind] = rows
    print(json.dumps(report["summary"], indent=1))
    _save(RESULTS / "step_judge_validation.json", report)


async def run(judge: StepJudge, llm: OllamaAdapter, args: argparse.Namespace) -> None:
    report: dict = {
        "label": args.label,
        "model": llm.model,
        "judge_model": judge.adapter.model,
        "prompt_version": STEP_JUDGE_VERSION,
        "runs_per_case": args.runs,
        "summary": {},
    }
    for kind, run_case in (("intent", run_intent_case), ("reply", run_reply_case)):
        if args.only and args.only != kind:
            continue
        rows = []
        for case in load_cases(kind):
            if args.case and case["id"] not in args.case:
                continue
            # The understanding runs without randomness, so once is enough.
            for number in range(1, (1 if kind == "intent" else args.runs) + 1):
                row = await run_case(case, llm, judge) | {"run": number}
                rows.append(row)
                if not row["passed"]:
                    print(f"FAIL {case['id']} [{case['stage']}] {case['caller']}")
                    print(f"     {row['output']}\n     {row['problems']} {row['reason']}")
        stages: dict[str, dict[str, int]] = {}
        for row in rows:
            stage = stages.setdefault(row["stage"], {"passed": 0, "total": 0})
            stage["total"] += 1
            stage["passed"] += row["passed"]
        report["summary"][kind] = {
            "passed": sum(r["passed"] for r in rows),
            "total": len(rows),
            "by_stage": stages,
        }
        report[kind] = rows
    print(json.dumps(report["summary"], indent=1))
    _save(RESULTS / f"{args.label}.steps.json", report)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="measure the judge itself")
    parser.add_argument("--label", default="run")
    parser.add_argument("--only", choices=("intent", "reply"))
    parser.add_argument("--case", action="append", help="run only this case")
    parser.add_argument("--runs", type=int, default=3, help="runs of each reply case")
    args = parser.parse_args()
    logging.disable(logging.INFO)
    settings = Settings()
    llm = OllamaAdapter(
        base_url=settings.ollama_base_url, model=settings.ollama_model, timeout_seconds=60.0
    )
    judge = StepJudge(llm)
    if args.validate:
        await validate(judge, settings.ollama_model)
    else:
        await run(judge, llm, args)


if __name__ == "__main__":
    asyncio.run(main())
