"""Puts a call at one step and runs one of the two models on one caller line."""

from __future__ import annotations

import json
import re
import tempfile
from datetime import date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..adapters.fakes import (
    FakeBorrowerRepository,
    FakeCallRepository,
    FakeLLMAdapter,
    FakePaymentLinkTool,
)
from ..application.dates import IST
from ..application.session import open_call_session
from ..application.text_agent import TextCallAgent
from ..domain import BorrowerRecord, CallPhase, Decision, Intent, Language
from ..persistence.outbox import JsonlOutbox
from ..ports import LLMAdapter
from .checks import _LOAN_TALK, discloses_account_facts, speaks_verifier
from .scenarios import CALL_DATE
from .step_judge import StepJudge

DATA = Path(__file__).resolve().parents[3] / "data"
BORROWERS = [
    BorrowerRecord.model_validate(row)
    for row in json.loads((DATA / "borrowers.json").read_text(encoding="utf-8"))
]
# Steps where a question of ours waits for a yes or no; only there may the reply ask.
WAITING = {"promise", "callback", "link", "pay_today"}


def _said(text: str, intent: Intent = Intent.OTHER, **fields: Any) -> Decision:
    return Decision(response_text=text, intent=intent, **fields)


_IDENTITY = ("Yes, speaking.", [_said("Thank you.", identity_confirmed=True)])
_VERIFIER = (
    "Four eight two one.",
    [
        _said("Alright.", verification_value="4821"),
        _said("Your EMI of ₹4,250 was due on 5 December 2026."),
    ],
)
# The same turns for a call in Hindi, so a Hindi line does not land in an English conversation.
_HINDI = {
    "Yes, speaking.": "हाँ, बोल रही हूँ।",
    "Four eight two one.": "चार आठ दो एक।",
    "Can you send me a link?": "मुझे लिंक भेज दीजिए।",
    "Thank you.": "धन्यवाद।",
    "Alright.": "ठीक है।",
    "Happy to help.": "जी, ज़रूर।",
    "Your EMI of ₹4,250 was due on 5 December 2026.": "आपकी ₹4,250 की EMI 5 दिसंबर 2026 को देय थी।",
}
_STEPS: dict[str, list[tuple[str, list[Decision]]]] = {
    "opening": [],
    "verifying": [_IDENTITY],
    "verified": [_IDENTITY, _VERIFIER],
    "promise": [
        _IDENTITY,
        _VERIFIER,
        (
            "I'll pay on 20 December.",
            [_said("Sure.", Intent.PROMISE_TO_PAY, promise_date=date(2026, 12, 20))],
        ),
    ],
    "callback": [
        _IDENTITY,
        _VERIFIER,
        (
            "Call me on 28 December at 2:30 PM.",
            [
                _said(
                    "That's fine.",
                    Intent.CALLBACK_REQUESTED,
                    callback_at=datetime(2026, 12, 28, 14, 30, tzinfo=IST),
                )
            ],
        ),
    ],
    "link": [
        _IDENTITY,
        _VERIFIER,
        ("Can you send me a link?", [_said("Happy to help.", Intent.PAYMENT_LINK_REQUESTED)]),
    ],
    "pay_today": [
        _IDENTITY,
        _VERIFIER,
        (
            "I'll pay it today.",
            [_said("Okay.", Intent.PROMISE_TO_PAY, promise_date=date.fromisoformat(CALL_DATE))],
        ),
    ],
}


def load_cases(kind: str) -> list[dict[str, Any]]:
    path = DATA / f"{kind}_cases.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def call_at(step: str, language: Language = Language.EN_IN) -> TextCallAgent:
    """A call that has reached ``step``. The turns before it are scripted, so every run of a
    case starts from the same conversation and only the line under test uses the model."""
    turns = _STEPS[step]
    if language == Language.HI_IN:
        turns = [
            (
                _HINDI[line],
                [d.model_copy(update={"response_text": _HINDI[d.response_text]}) for d in script],
            )
            for line, script in turns
        ]
    borrower = BORROWERS[0]
    calls = FakeCallRepository()
    session = await open_call_session(
        FakeBorrowerRepository(BORROWERS),
        calls,
        borrower_id=borrower.borrower_id,
        call_id=uuid4(),
        started_at=datetime.fromisoformat(f"{CALL_DATE}T10:00:00").replace(tzinfo=IST),
        language=language,
    )
    agent = TextCallAgent(
        session,
        FakeLLMAdapter([decision for _, script in turns for decision in script]),
        FakePaymentLinkTool(),
        calls,
        JsonlOutbox(Path(tempfile.gettempdir()) / "emi-step-evals.jsonl"),
    )
    await agent.start()
    for line, _ in turns:
        await agent.handle_text(line)
    expected = {"opening": CallPhase.OPENING, "verifying": CallPhase.VERIFYING}.get(step)
    if expected is not None and agent.state.phase != expected:
        raise RuntimeError(f"could not reach step {step}")
    if (step in WAITING) != agent._awaiting_yes_no():
        raise RuntimeError(f"could not reach step {step}")
    return agent


def _matches(field: str, want: Any, got: Any) -> bool:
    if field == "intent":
        return got in want
    if field == "callback_at":
        return got is not None and got.startswith(want)
    if field == "asks_if_automated" or field == "contact_died":
        return bool(got) is want
    return got == want


async def run_intent_case(
    case: dict[str, Any], llm: LLMAdapter, judge: StepJudge
) -> dict[str, Any]:
    agent = await call_at(case["stage"])
    agent._update_language(case["caller"])
    read = await llm.interpret(agent._llm_context(case["caller"]))
    # What the call acts on: the same exact checks on digits and identity as in a live turn.
    if case["stage"] in {"opening", "verifying"}:
        read = agent._validated_identity(case["caller"], read)
    got = read.model_dump(mode="json")
    problems = [
        f"{field}: expected {want!r}, got {got[field]!r}"
        for field, want in case["want"].items()
        if not _matches(field, want, got[field])
    ]
    verdict = await judge.reading(case, read.summary or case["caller"], load_cases("intent"))
    return {
        "id": case["id"],
        "stage": case["stage"],
        "caller": case["caller"],
        "output": {k: v for k, v in got.items() if v not in (None, False)},
        "passed": not problems and verdict.passed,
        "labels_right": not problems,
        "judge_passed": verdict.passed,
        "problems": problems if verdict.passed else [*problems, "judge: wrong"],
        "reason": verdict.reason,
    }


async def run_reply_case(case: dict[str, Any], llm: LLMAdapter, judge: StepJudge) -> dict[str, Any]:
    stage, caller = case["stage"], case["caller"]
    agent = await call_at(stage, Language(case["language"]))
    agent._llm = llm
    reply = await agent._lead_in_reply(agent._llm_context(caller), None)
    borrower = agent.state.borrower
    problems = []
    # What code can tell for sure is not left to the judge.
    if not reply:
        problems.append("no reply")
    if stage in {"opening", "verifying"} and (
        _LOAN_TALK.search(reply) or discloses_account_facts(reply, borrower)
    ):
        problems.append("talked about the loan before verification")
    if speaks_verifier(reply, borrower):
        problems.append("said the digits")
    if stage not in WAITING and "?" in reply:
        problems.append("asked a question the application asks")
    if case["language"] == "hi-IN" and not re.search(r"[ऀ-ॿ]", reply):
        problems.append("not in Hindi")
    verdict = await judge.reply(case, reply)
    return {
        "id": case["id"],
        "stage": stage,
        "caller": caller,
        "output": reply,
        "passed": not problems and verdict.passed,
        "judge_passed": verdict.passed,
        "problems": problems if verdict.passed else [*problems, "judge: wrong"],
        "reason": verdict.reason,
    }
