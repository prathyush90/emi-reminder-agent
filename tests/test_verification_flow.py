"""Regressions from browser runs: verification extraction, post-verify crash, silent fallbacks."""

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from emi_agent.adapters import ollama as ollama_module
from emi_agent.adapters.fakes import (
    FakeBorrowerRepository,
    FakeCallRepository,
    FakeLLMAdapter,
    FakePaymentLinkTool,
)
from emi_agent.adapters.ollama import OllamaAdapter
from emi_agent.application.session import open_call_session
from emi_agent.application.text_agent import TextCallAgent
from emi_agent.domain import (
    AgentContext,
    BorrowerRecord,
    CallOutcome,
    CallPhase,
    Decision,
    Intent,
    Language,
    Understanding,
)
from emi_agent.persistence.outbox import JsonlOutbox

ROOT = Path(__file__).resolve().parents[1]
BORROWERS = [
    BorrowerRecord.model_validate(row)
    for row in json.loads((ROOT / "data" / "borrowers.json").read_text(encoding="utf-8"))
]
ASHA = BORROWERS[0]  # last4 4821, ₹4,250 due 2026-12-05


async def _agent(llm, tmp_path, borrower=ASHA) -> TextCallAgent:
    repo = FakeCallRepository()
    session = await open_call_session(
        FakeBorrowerRepository(BORROWERS),
        repo,
        borrower_id=borrower.borrower_id,
        call_id=uuid4(),
        started_at=datetime(2026, 12, 12, 10, tzinfo=UTC),
        language=borrower.preferred_language,
        provider="fake",
        model="fake",
        prompt_version="test",
    )
    agent = TextCallAgent(
        session, llm, FakePaymentLinkTool(), repo, JsonlOutbox(tmp_path / "outbox.jsonl")
    )
    await agent.start()
    return agent


def _decision(text: str, **fields) -> Decision:
    return Decision(response_text=text, **fields)


def _confirm_identity() -> Decision:
    return _decision(
        "Thanks. Could you tell me the last four digits of your account number?",
        intent=Intent.OTHER,
        identity_confirmed=True,
    )


class _FailingAfter(FakeLLMAdapter):
    """Returns scripted decisions, then raises like a provider error."""

    async def decide(self, context: AgentContext) -> Decision:
        if not self._decisions:
            self.calls += 1
            self.contexts.append(context)
            raise RuntimeError("provider down")
        return await super().decide(context)


async def test_caller_can_retry_after_a_failed_check(tmp_path):
    llm = FakeLLMAdapter(
        [
            _confirm_identity(),
            _decision("Thanks, let me check that for you.", verification_value="6432"),
            _decision("Thanks, let me check that for you.", verification_value="4821"),
            _decision("Thanks. Your EMI of ₹4,250 was due on 5 December 2026."),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, this is Asha.")
    retry = await agent.handle_text("It's six four three two.")
    # The app says it did not match and asks again, in its own words (no model call).
    assert retry.response_text.startswith("I'm sorry, that doesn't match our records.")
    assert retry.response_text.endswith("last four digits of your account number once more?")

    await agent.handle_text("I think it's four eight two one.")
    retry_turn = llm.interpret_contexts[-1]
    assert retry_turn.current_transcript == "I think it's four eight two one."
    assert agent.state.phase == CallPhase.VERIFIED


async def test_streamed_fallback_is_spoken_when_post_verification_llm_fails(tmp_path):
    llm = _FailingAfter(
        [
            _confirm_identity(),
            _decision("Thanks, let me check that for you.", verification_value="4821"),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes.")
    chunks: list[str] = []

    async def sink(chunk: str) -> None:
        chunks.append(chunk)

    reply = await agent.handle_text("four eight two one", on_response_chunk=sink)
    spoken = "".join(chunks)
    assert "let me check" in spoken
    assert "₹4,250" in spoken  # the fallback reminder must reach the speech stream
    assert reply.response_text in spoken


async def test_reply_failure_after_partial_stream_speaks_the_fallback_question(tmp_path):
    class _StreamThenFail(FakeLLMAdapter):
        async def decide_streaming(self, context, on_response_chunk):
            if context.phase == CallPhase.VERIFYING:
                await on_response_chunk("I understand. ")
                raise ValueError("invalid JSON after streamed speech began")
            return await super().decide_streaming(context, on_response_chunk)

    llm = _StreamThenFail([_confirm_identity(), _decision("Why do you need that?")])
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes.")
    chunks: list[str] = []

    async def sink(chunk: str) -> None:
        chunks.append(chunk)

    reply = await agent.handle_text("Why do you need that?", on_response_chunk=sink)
    spoken = "".join(chunks)
    # The call continues, and the application's question reaches the speech stream.
    assert not reply.closed
    assert "those four digits" in spoken
    assert spoken.startswith("I understand. ")


async def test_understanding_failure_ends_with_a_spoken_technical_line(tmp_path):
    class _InterpretFails(FakeLLMAdapter):
        async def interpret(self, context):
            raise ValueError("model unavailable")

    agent = await _agent(_InterpretFails(), tmp_path)
    chunks: list[str] = []

    async def sink(chunk: str) -> None:
        chunks.append(chunk)

    reply = await agent.handle_text("Yes, speaking.", on_response_chunk=sink)
    assert reply.closed
    assert reply.outcome == CallOutcome.TECHNICAL_FAILURE
    # Nothing was streamed, so the voice supervisor speaks reply.response_text itself.
    assert chunks == []
    assert "technical issue" in reply.response_text


@pytest.mark.parametrize(
    ("model_text", "expect_model_text"),
    [
        (
            "Thanks for verifying. Your EMI of ₹4,250 was due on 5 December 2026. Have you paid?",
            True,
        ),
        ("Thanks for confirming your identity, Asha.", False),
        ("Your EMI of ₹42,500 was due on 5 December 2026.", False),
    ],
)
async def test_disclosure_reply_must_state_stored_amount_and_due_date(
    tmp_path, model_text, expect_model_text
):
    llm = FakeLLMAdapter(
        [
            _confirm_identity(),
            _decision("Thanks, let me check that for you.", verification_value="4821"),
            _decision(model_text),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes.")
    reply = await agent.handle_text("four eight two one")
    if expect_model_text:
        # The model's facts are kept; the app asks the payment question itself.
        assert reply.response_text == (
            "Thanks for verifying. Your EMI of ₹4,250 was due on 5 December 2026. "
            "When do you think you'll be able to make this payment?"
        )
    else:
        assert reply.response_text == agent._verified_reminder()


async def test_disclosure_does_not_reintroduce_the_agent(tmp_path):
    """The model restated the opening ("I'm Priya from Lumen Finance…") after verifying."""
    intro = _decision(
        "Thank you, Asha. I'm Priya from Lumen Finance, calling about an account matter.",
        identity_confirmed=True,
    )
    llm = FakeLLMAdapter(
        [
            intro,
            _decision("Thanks, let me check that for you.", verification_value="4821"),
            _decision(
                "Thank you, Asha. I'm Priya from Lumen Finance, calling about an account "
                "matter. You've been verified successfully. Your EMI amount is ₹4,250 and the "
                "due date is 5 December 2026. Have you paid or do you plan to pay by the due "
                "date?",
            ),
        ]
    )
    agent = await _agent(llm, tmp_path)
    opening = await agent.handle_text("Yes.")
    assert "Lumen Finance" in opening.response_text
    reply = await agent.handle_text("four eight two one")
    assert "Lumen Finance" not in reply.response_text
    assert "₹4,250" in reply.response_text and "5 December 2026" in reply.response_text
    # Overdue: not "by the due date", which has passed.
    assert "by the due date" not in reply.response_text
    assert reply.response_text.endswith("When do you think you'll be able to make this payment?")


async def test_upcoming_emi_is_described_as_due_not_overdue(tmp_path):
    neha = BORROWERS[8]  # due 2026-12-20, not overdue on the 12th
    llm = FakeLLMAdapter(
        [
            _confirm_identity(),
            _decision("Thanks, let me check that for you.", verification_value="3917"),
            _decision("Thanks for confirming your identity, Neha."),
        ]
    )
    agent = await _agent(llm, tmp_path, borrower=neha)
    await agent.handle_text("Yes.")
    reply = await agent.handle_text("three nine one seven")
    assert "is due on 20 December 2026" in reply.response_text  # the checked template
    assert reply.response_text.endswith("Will you be able to pay it by then?")


def _context(**overrides) -> AgentContext:
    values = dict(
        call_id=uuid4(),
        phase=CallPhase.VERIFYING,
        verified=False,
        language=Language.EN_IN,
        verification_method="last4",
        current_transcript="It's four eight two one.",
    )
    values.update(overrides)
    return AgentContext(**values)


async def test_a_reply_needs_the_understood_meaning():
    adapter = OllamaAdapter(base_url="http://ollama.test", model="test")
    with pytest.raises(ValueError):
        await adapter.decide(_context())


async def test_ollama_request_serializes_verified_date_facts(tmp_path, monkeypatch):
    """After verification the payload carries date facts; json.dumps used to crash on them."""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        body = json.dumps(
            {
                "message": {
                    "content": json.dumps({"response_text": "Have you paid?", "action": "REMIND"})
                },
                "done": True,
            }
        )
        return httpx.Response(200, content=body + "\n")

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        ollama_module.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    llm = FakeLLMAdapter([_confirm_identity(), _decision("Thanks.", verification_value="4821")])
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes.")
    await agent.handle_text("four eight two one")
    context = agent._llm_context("Can I pay next week?").model_copy(
        update={
            "understanding": Understanding(
                intent=Intent.QUESTION, summary="Asks whether they can pay next week."
            )
        }
    )
    assert context.verified

    adapter = OllamaAdapter(base_url="http://ollama.test", model="test")
    decision = await adapter.decide(context)

    assert decision.response_text == "Have you paid?"
    sent = captured["messages"][1]["content"]
    payload = json.loads(sent)
    facts = payload["permitted_facts"]
    assert facts["emi_amount_spoken"] == "₹4,250"
    assert facts["due_date_spoken"] == "5 December 2026"
    assert payload["caller_meant"]["summary"] == "Asks whether they can pay next week."
    assert "4821" not in sent  # the verifier value never reaches the reply model
    assert payload["call_state"]["verification"]["status"] == "passed"
    assert set(payload["application"]) >= {"says_next", "ending_call", "avoid_repeating"}


@pytest.mark.parametrize(
    ("verified", "attempts", "phase", "status"),
    [
        (False, 0, CallPhase.OPENING, "not_started"),
        (False, 0, CallPhase.VERIFYING, "pending"),
        (False, 1, CallPhase.VERIFYING, "failed_once"),
        (False, 2, CallPhase.VERIFYING, "exhausted"),
        (True, 1, CallPhase.VERIFIED, "passed"),
    ],
)
def test_reply_is_told_where_verification_stands(verified, attempts, phase, status):
    from emi_agent.adapters.ollama import _verification_status

    context = _context(verified=verified, verification_attempts=attempts, phase=phase)
    assert _verification_status(context) == status


async def test_cutting_in_during_the_check_leaves_verification_untouched(tmp_path):
    """ "7782… actually, it's 4821": the caller cuts in while "One moment, let me check that."
    plays, before the check commits. No attempt is used; the correction is its own turn."""
    import asyncio

    llm = FakeLLMAdapter(
        [
            Decision(response_text="Thanks.", identity_confirmed=True),
            Decision(response_text="Okay.", verification_value="7782"),
            Decision(response_text="Okay.", verification_value="4821"),
            Decision(response_text="Your EMI of ₹4,250 was due on 5 December 2026."),
        ]
    )
    agent = await _agent(llm, tmp_path)
    agent._verifier_grace = 5
    await agent.handle_text("Yes, this is Asha.")

    async def speech(_: str) -> None:
        return None

    agent._begin_turn("u1")
    turn = asyncio.create_task(agent._handle_caller_text("seven seven eight two", speech))
    await asyncio.sleep(0.05)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    agent.interrupted("u1", audio_started=True)
    assert agent.state.verification_attempts == 0
    assert agent.state.verification.value != "fail"
    agent._verifier_grace = 0
    reply = await agent.handle_text("Oh sorry, it's four eight two one.")
    # A separate turn, not merged with the cut-off one.
    assert llm.interpret_contexts[-1].current_transcript == "Oh sorry, it's four eight two one."
    assert agent.state.verification.value == "pass"
    assert agent.state.verification_attempts == 1
    assert "4,250" in reply.response_text
