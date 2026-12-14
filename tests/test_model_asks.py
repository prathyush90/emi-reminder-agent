"""The model asks about paying and calling back; the application only says what is needed."""

from __future__ import annotations

import json
import re

import httpx
import pytest
from test_call_flows import _agent, _disclosure, _identity, _Speech, _turn, _verifier
from test_verification_flow import _context

import emi_agent.adapters.ollama as ollama_module
from emi_agent.adapters.fakes import FakeLLMAdapter, FakePaymentLinkTool
from emi_agent.adapters.ollama import OllamaAdapter
from emi_agent.adapters.ollama_prompts import ASK_GOALS, ask_system
from emi_agent.application import text_agent
from emi_agent.domain import (
    Ask,
    CallOutcome,
    CallPhase,
    Intent,
    PaymentLinkResult,
    PaymentLinkStatus,
    Turn,
)


async def _verified(tmp_path, *turns, questions=()):
    """After verification; `questions` are the model's, the first one for the disclosure."""
    llm = FakeLLMAdapter(
        [_identity(), _verifier(), _disclosure(), *turns],
        questions=["When can you pay?", *questions],
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, this is Asha.")
    await agent.handle_text("Four eight two one.")
    return agent, llm


def test_the_application_has_no_question_of_its_own_about_paying_or_a_callback():
    """Only read-backs and link consent are still worded by the application."""
    source = open(text_agent.__file__, encoding="utf-8").read()
    asked = re.compile(
        r"When do you think|able to pay it by|What date do you expect|correct date I should"
        r"|What future date|later date work|good time to call you|suits you\?|plan to pay by"
        r"|tell me a payment date|कब तक कर पाएँगे|किस तारीख"
    )
    assert asked.findall(source) == []


async def test_the_models_question_is_spoken_as_written(tmp_path):
    agent, llm = await _verified(
        tmp_path,
        _turn("I don't have that information.", Intent.QUESTION),
        questions=["Any idea which day works for paying it?"],
    )
    speech = _Speech()
    reply = await agent.handle_text("What's my interest rate?", on_response_chunk=speech)
    whole = "I don't have that information. Any idea which day works for paying it?"
    assert speech.text.strip() == whole == reply.response_text
    assert llm.asked[-1] == (Ask.PAYMENT_DAY, "I don't have that information.", None)
    assert agent.state.recent_turns[-1].text == whole


async def test_the_model_can_leave_the_payment_question_out(tmp_path):
    """ "I've already paid, can you check?" was followed by "When will you pay?"."""
    agent, _ = await _verified(
        tmp_path, _turn("Our team will check it.", Intent.QUESTION), questions=[""]
    )
    speech = _Speech()
    reply = await agent.handle_text("I'm sure I paid, can you check?", on_response_chunk=speech)
    assert speech.text.strip() == reply.response_text == "Our team will check it."
    assert not reply.closed and agent.state.last_ask is None


async def test_a_failed_question_never_breaks_the_turn(tmp_path, monkeypatch):
    agent, llm = await _verified(tmp_path, _turn("It is ₹4,250.", Intent.QUESTION))

    async def broken(*args, **kwargs):
        raise RuntimeError("model down")

    monkeypatch.setattr(llm, "ask", broken)
    reply = await agent.handle_text("How much was it?")
    assert reply.response_text == "It is ₹4,250." and not reply.closed


@pytest.mark.parametrize(
    ("intent", "said", "what"),
    [
        (Intent.QUESTION, "How much is it?", Ask.PAYMENT_DAY),
        (Intent.PROMISE_TO_PAY, "I'll pay soon.", Ask.PROMISED_DAY),
        (Intent.PROMISE_TO_PAY, "I'll pay on the first of December.", Ask.PAST_DAY),
        (Intent.REFUSE_TO_PAY, "I'm not paying.", Ask.LATER_DAY),
        (Intent.CALLBACK_REQUESTED, "Call me later.", Ask.CALLBACK),
        (Intent.CALLBACK_REQUESTED, "Call me tomorrow.", Ask.CALLBACK_TIME),
        (Intent.CALLBACK_REQUESTED, "Call me on December first at 2 PM.", Ask.CALLBACK_PAST),
    ],
)
async def test_the_application_says_what_is_needed(tmp_path, intent, said, what):
    agent, llm = await _verified(tmp_path, _turn("Okay.", intent))
    await agent.handle_text(said)
    assert llm.asked[-1][0] == what


async def test_a_named_day_is_read_back_by_the_application_not_asked_about(tmp_path):
    agent, llm = await _verified(tmp_path, _turn("Sure.", Intent.PROMISE_TO_PAY))
    asked = len(llm.asked)
    reply = await agent.handle_text("I'll pay on 20 December.")
    assert "20 December 2026" in reply.response_text and len(llm.asked) == asked


async def test_a_wrong_read_back_is_asked_again_by_the_model(tmp_path):
    agent, llm = await _verified(tmp_path, _turn("Sure.", Intent.PROMISE_TO_PAY))
    await agent.handle_text("I'll pay on 20 December.")
    await agent.handle_text("No.")
    assert llm.asked[-1][0] == Ask.CORRECT_DAY


class _FailingTool(FakePaymentLinkTool):
    async def create_payment_link(self, request):
        return PaymentLinkResult(
            succeeded=False, status=PaymentLinkStatus.FAILED, safe_message="down"
        )


async def test_the_application_reports_a_failed_link_and_the_model_asks(tmp_path):
    agent, llm = await _verified(tmp_path, _turn("Sure.", Intent.PAYMENT_LINK_REQUESTED))
    agent._payment_link_tool = _FailingTool()
    await agent.handle_text("Send me a link.")
    speech = _Speech()
    await agent.handle_text("Yes.", on_response_chunk=speech)
    assert "no link was sent. [day_without_link]?" in speech.text
    assert llm.asked[-1][0] == Ask.DAY_WITHOUT_LINK


async def test_the_same_question_without_an_answer_is_still_bounded(tmp_path):
    """Counted by what was asked, not by the words: the model words it differently each time."""
    agent, _ = await _verified(
        tmp_path,
        _turn("Okay.", Intent.PROMISE_TO_PAY),
        *[_turn("Okay.", Intent.AFFIRM)] * 3,
        questions=["Which day?", "What day suits you?", "Could you name a day?"],
    )
    await agent.handle_text("I'll pay.")
    replies = [await agent.handle_text("Yes.") for _ in range(3)]
    assert [reply.closed for reply in replies] == [False, False, True]
    assert replies[-1].outcome == CallOutcome.INFORMATION_UNCLEAR


# ---- the request to the model ------------------------------------------------------------


def _model(monkeypatch, answer: dict) -> tuple[OllamaAdapter, list[dict]]:
    sent: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        body = json.dumps({"message": {"content": json.dumps(answer)}, "done": True})
        return httpx.Response(200, text=body + "\n")

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        ollama_module.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )
    return OllamaAdapter(base_url="http://ollama.test", model="m"), sent


@pytest.mark.parametrize(
    ("paid", "upset", "spoken"), [(False, False, "When?"), (True, False, ""), (False, True, "")]
)
async def test_nothing_is_asked_when_the_model_says_it_has_no_place(
    monkeypatch, paid, upset, spoken
):
    adapter, _ = _model(
        monkeypatch,
        {
            "about_a_payment_already_made": paid,
            "upset_or_leaving": upset,
            "response_text": "When?",
        },
    )
    context = _context(phase=CallPhase.INTENT, verified=True)
    assert await adapter.ask(context, Ask.PAYMENT_DAY, just_said="Okay.") == spoken


async def test_the_model_sees_its_last_question_so_it_can_word_it_differently(monkeypatch):
    adapter, sent = _model(monkeypatch, {"response_text": "Which day?"})
    context = _context(phase=CallPhase.INTENT, verified=True)
    said = Turn(
        role="agent",
        text="Okay. When can you pay?",
        language=context.language,
        occurred_at="2026-12-12T10:00:00Z",
    )
    context = context.model_copy(update={"recent_turns": [said]})
    await adapter.ask(context, Ask.PROMISED_DAY, just_said="Sure.")
    payload = json.loads(sent[0]["messages"][1]["content"])
    assert payload["you_asked_before"] == "When can you pay?"
    assert payload["you_just_said"] == "Sure."


def test_every_question_has_instructions_and_callbacks_never_mention_the_loan():
    assert set(ASK_GOALS) == set(Ask)
    for what in Ask:
        text = ask_system("Asha Nair", what, "15 December 2026")
        assert "{" not in text
        if what.value.startswith("callback"):
            assert "Never mention a loan" in text
