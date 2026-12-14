"""Before verification a "refusal" is read once more: doubts and digits are not refusals."""

from __future__ import annotations

import json

import httpx
import pytest
from test_verification_flow import _agent, _context

import emi_agent.adapters.ollama as ollama_module
from emi_agent.adapters.ollama import OllamaAdapter
from emi_agent.adapters.ollama_prompts import REFUSAL_SYSTEM
from emi_agent.domain import CallPhase, Intent, VerificationStatus


def _model(monkeypatch, does: str | None, verifier_value: str | None = None) -> OllamaAdapter:
    """First reading: always "decline". Second look: `does` (None: it must not be asked)."""

    def handler(request: httpx.Request) -> httpx.Response:
        sent = json.loads(request.content)
        if sent["messages"][0]["content"] == REFUSAL_SYSTEM:
            assert does is not None, "the second look was not expected"
            content = {"caller_means": "x", "does": does}
        elif "response_text" in sent["format"]["properties"]:
            content = {"response_text": "I understand."}
        else:
            content = {"intent": "decline", "verifier_value": verifier_value, "summary": "x"}
        body = json.dumps({"message": {"content": json.dumps(content)}, "done": True})
        return httpx.Response(200, text=body + "\n")

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        ollama_module.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    return OllamaAdapter(base_url="http://ollama.test", model="m")


@pytest.mark.parametrize(
    ("does", "intent"),
    [
        ("refuses", Intent.DECLINE),
        ("asks_or_doubts", Intent.QUESTION),
        ("gives_it", Intent.VERIFIER),
    ],
)
async def test_a_refusal_before_verification_is_read_again(monkeypatch, does, intent):
    understanding = await _model(monkeypatch, does).interpret(_context())
    assert understanding.intent == intent


async def test_a_verified_caller_saying_no_is_not_read_again(monkeypatch):
    context = _context(phase=CallPhase.INTENT, verified=True)
    assert (await _model(monkeypatch, None).interpret(context)).intent == Intent.DECLINE


async def _verifying(llm, tmp_path):
    agent = await _agent(llm, tmp_path)
    agent.state.phase = CallPhase.VERIFYING
    return agent


async def test_doubts_never_end_the_call(monkeypatch, tmp_path):
    agent = await _verifying(_model(monkeypatch, "asks_or_doubts"), tmp_path)
    for _ in range(6):
        reply = await agent.handle_text("No. But how do I know you are from Lumen Finance?")
        assert not reply.closed
    assert agent.state.verification_declines == 0


async def test_three_real_refusals_still_end_the_call(monkeypatch, tmp_path):
    agent = await _verifying(_model(monkeypatch, "refuses"), tmp_path)
    closed = [(await agent.handle_text("No, I won't tell you.")).closed for _ in range(3)]
    assert closed == [False, False, True]


async def test_right_digits_count_even_when_first_read_as_a_refusal(monkeypatch, tmp_path):
    """A caller with two refusals behind them gave the right digits and was hung up on."""
    agent = await _verifying(_model(monkeypatch, "gives_it"), tmp_path)
    agent.state.verification_declines = 2
    reply = await agent.handle_text("It's four eight two one.")
    assert agent.state.verification == VerificationStatus.PASS
    assert not reply.closed


async def test_wrong_digits_read_as_a_refusal_use_an_attempt(monkeypatch, tmp_path):
    agent = await _verifying(_model(monkeypatch, "gives_it"), tmp_path)
    await agent.handle_text("It's nine nine one two.")
    assert agent.state.verification_attempts == 1
    assert agent.state.verification != VerificationStatus.PASS
