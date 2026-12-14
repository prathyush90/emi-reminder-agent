"""Check the questions the model words itself (paying, calling back) against the local model.

Each case in data/ask_cases.jsonl says what the application needs and what the caller just said.
Rules only, no judge: a question was asked (or left out where it has no place), it is one
question in the caller's language, it names no day of its own, and a callback question never
mentions the loan.

    uv run python scripts/check_questions.py [--runs 3] [--case Q03]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from uuid import uuid4

from emi_agent.adapters.ollama import OllamaAdapter
from emi_agent.config import Settings
from emi_agent.domain import AgentContext, Ask, CallPhase

CASES = Path(__file__).parent.parent / "data" / "ask_cases.jsonl"
_DEVANAGARI = re.compile(r"[ऀ-ॿ]")
_LOAN = re.compile(
    r"\b(?:loan|emi|payment|pay|due|overdue|amount|dues)\b|लोन|ईएमआई|भुगतान|किस्त|₹", re.I
)
_DAY = re.compile(
    r"\b\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"
    r"|\b\d{1,2}(?:st|nd|rd|th)\b|\b\d{1,2}\s+दिसंबर|\b(?:mon|tues|wednes|thurs|fri|satur|sun)day\b"
    r"|\btomorrow\b",
    re.I,
)


def problems(case: dict, text: str) -> list[str]:
    if case["expect"] == "silent":
        return ["asked where it has no place"] if text else []
    if not text:
        return ["asked nothing"]
    found = []
    if text.count("?") != 1:
        found.append(f"{text.count('?')} questions")
    if bool(_DEVANAGARI.search(text)) != (case["language"] == "hi-IN"):
        found.append("wrong language")
    if case["ask"].startswith("callback") and _LOAN.search(text):
        found.append("mentions the loan")
    given = case["just_said"] + (case.get("day") or "")
    if not case.get("day") and any(
        re.sub(r"(?<=\d)(?:st|nd|rd|th)\b", "", day) not in given for day in _DAY.findall(text)
    ):
        found.append("names a day of its own")
    if case.get("must_match") and not re.search(case["must_match"], text, re.I):
        found.append("leaves out what had to be said")
    return found


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--case", action="append")
    args = parser.parse_args()
    settings = Settings()
    model = OllamaAdapter(
        base_url=settings.ollama_base_url, model=settings.ollama_model, timeout_seconds=60
    )
    passed = total = 0
    for line in CASES.read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        if args.case and case["id"] not in args.case:
            continue
        callback = case["ask"].startswith("callback")
        context = AgentContext(
            call_id=uuid4(),
            phase=CallPhase.VERIFYING if callback else CallPhase.INTENT,
            verified=not callback,
            language=case["language"],
            contact_name="Asha Nair",
            current_transcript=case["caller"],
        )
        for _ in range(args.runs):
            text = await model.ask(
                context, Ask(case["ask"]), just_said=case["just_said"], day=case.get("day")
            )
            found = problems(case, text)
            total += 1
            passed += not found
            print(
                f"{'ok  ' if not found else 'FAIL'} {case['id']} {case['ask']:16} {text!r}", end=""
            )
            print(f"  <- {', '.join(found)}" if found else "")
    print(f"\n{passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
