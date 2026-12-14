"""Call-flow rules of the understand-then-reply design, with a scripted model.

Each scripted Decision stands for one caller turn: the fake's interpret() reads the caller's
meaning from it, and the reply for that turn is its response_text.
"""

import json
from datetime import UTC, date, datetime
from pathlib import Path
from uuid import uuid4
from zoneinfo import ZoneInfo

import pytest

from emi_agent.adapters.fakes import (
    FakeBorrowerRepository,
    FakeCallRepository,
    FakeLLMAdapter,
    FakePaymentLinkTool,
)
from emi_agent.adapters.ollama_prompts import INTERPRET_SCHEMA, for_verified_caller
from emi_agent.application.session import open_call_session
from emi_agent.application.spoken_numbers import says_fewer_than_four_digits
from emi_agent.application.text_agent import NOT_HEARD_MARKER, TextCallAgent
from emi_agent.domain import (
    AgentContext,
    Ask,
    BorrowerRecord,
    CallOutcome,
    CallPhase,
    Decision,
    Intent,
    Language,
    TranscriptEvent,
)
from emi_agent.persistence.outbox import JsonlOutbox

ROOT = Path(__file__).resolve().parents[1]
BORROWERS = [
    BorrowerRecord.model_validate(row)
    for row in json.loads((ROOT / "data" / "borrowers.json").read_text(encoding="utf-8"))
]
ASHA = BORROWERS[0]  # last4 4821, ₹4,250 due 2026-12-05 (overdue on the 12th)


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


def _turn(text: str = "Okay.", intent: Intent = Intent.OTHER, **fields) -> Decision:
    return Decision(response_text=text, intent=intent, **fields)


def _identity() -> Decision:
    return _turn("Thanks for confirming.", identity_confirmed=True)


def _verifier(value: str = "4821") -> Decision:
    return _turn("Thanks.", verification_value=value)


def _disclosure() -> Decision:
    return _turn("Thanks. Your EMI of ₹4,250 was due on 5 December 2026. When will you pay?")


async def _verified_agent(tmp_path, *more: Decision) -> tuple[TextCallAgent, FakeLLMAdapter]:
    llm = FakeLLMAdapter([_identity(), _verifier(), _disclosure(), *more])
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, this is Asha.")
    await agent.handle_text("Four eight two one.")
    assert agent.state.phase == CallPhase.VERIFIED
    return agent, llm


class _Speech:
    """Collects what reaches the speech stream."""

    def __init__(self) -> None:
        self.chunks: list[str] = []

    async def __call__(self, chunk: str) -> None:
        self.chunks.append(chunk)

    @property
    def text(self) -> str:
        return "".join(self.chunks)


# ---- before verification ----------------------------------------------------------------


async def test_wrong_number_closes_without_account_details(tmp_path):
    llm = FakeLLMAdapter(
        [_turn("Sorry to bother you.", Intent.WRONG_NUMBER)], speakers=["someone_else"]
    )
    agent = await _agent(llm, tmp_path)
    reply = await agent.handle_text("Wrong number, there's no Asha here.")
    assert reply.closed and reply.outcome == CallOutcome.WRONG_NUMBER
    assert "4,250" not in reply.response_text
    assert agent.final_outcome is not None and not agent.final_outcome.escalate_to_human


async def test_borrower_asking_who_is_calling_is_not_asked_their_name_again(tmp_path):
    """ "Yes, you are. But who's this?": the model reads the borrower as speaking and the
    turn as a question; the call moves on to verification instead of re-asking the name."""
    llm = FakeLLMAdapter(
        [_turn("I'm Priya from Lumen Finance, calling about an account matter.", Intent.QUESTION)],
        speakers=["contact"],
    )
    agent = await _agent(llm, tmp_path)
    reply = await agent.handle_text("Yes. You are. But who's this?")
    assert not reply.closed
    assert agent.state.phase == CallPhase.VERIFYING
    assert "Am I speaking with" not in reply.response_text
    assert reply.response_text.endswith(
        "Could you tell me the last four digits of your Lumen Finance account number?"
    )


async def test_unclear_speaker_asking_who_is_calling_is_asked_to_confirm(tmp_path):
    llm = FakeLLMAdapter(
        [_turn("I'm Priya from Lumen Finance.", Intent.QUESTION)], speakers=["unclear"]
    )
    agent = await _agent(llm, tmp_path)
    reply = await agent.handle_text("Who is this?")
    assert agent.state.phase == CallPhase.OPENING
    assert reply.response_text.endswith("Am I speaking with Asha Nair?")


async def test_busy_caller_without_a_time_is_not_pressed(tmp_path):
    """Busy and annoyed, no time given even when asked: close politely as a callback."""
    llm = FakeLLMAdapter(
        [
            _identity(),
            _turn(
                "I understand you're busy.",
                Intent.CALLBACK_REQUESTED,
            ),
            _turn("Okay.", Intent.CALLBACK_REQUESTED),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, this is Asha.")
    ask = await agent.handle_text("I'm very busy right now, you're wasting my time.")
    assert llm.asked[-1][0] == Ask.CALLBACK and ask.response_text.endswith("[callback]?")
    assert "last four digits" not in ask.response_text  # not pressed for the verifier
    assert ask.response_text.startswith("I understand you're busy.")
    done = await agent.handle_text("Can you not understand? I'm busy.")
    assert done.closed and done.outcome == CallOutcome.CALLBACK_REQUESTED
    assert "call you back later" in done.response_text
    assert agent.final_outcome.callback_at is None and agent.final_outcome.callback_requested


async def test_callback_day_given_to_an_open_question_is_kept(tmp_path):
    """ "When would be a good time?" is not a yes/no question: "call me back tomorrow" gives
    the day (even if the model also reports a "yes"), and only the hour is asked next."""
    llm = FakeLLMAdapter(
        [
            _identity(),
            _turn("I understand you're busy.", Intent.CALLBACK_REQUESTED),
            _turn("Sure.", Intent.CALLBACK_REQUESTED),
        ],
        answers=["yes"],
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, this is Asha.")
    await agent.handle_text("I'm busy right now.")
    reply = await agent.handle_text("Maybe tomorrow. Call me back tomorrow.")
    assert not llm.interpret_contexts[-1].awaiting_answer
    assert not reply.closed
    assert reply.response_text == "Sure. [callback_time 13 December 2026]?"


_INTRO = "Thank you, Asha. I'm Priya from Lumen Finance, calling about an account matter."


async def test_who_is_calling_is_still_answered_with_the_introduction(tmp_path):
    llm = FakeLLMAdapter(
        [
            _turn(_INTRO, identity_confirmed=True),
            _turn(
                "I'm Priya from Lumen Finance, calling about an account matter.", Intent.QUESTION
            ),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, this is Asha.")
    reply = await agent.handle_text("Sorry, who did you say you were?")
    assert "Priya from Lumen Finance" in reply.response_text


async def test_a_reply_that_is_all_repeats_is_still_spoken(tmp_path):
    llm = FakeLLMAdapter(
        [
            _turn(_INTRO, identity_confirmed=True),
            _turn("I'm Priya from Lumen Finance, calling about an account matter.", Intent.OTHER),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, this is Asha.")
    reply = await agent.handle_text("hmm")
    assert reply.response_text.strip()  # never silence


async def test_third_party_closes_and_shares_nothing(tmp_path):
    llm = FakeLLMAdapter(
        [_turn("Thank you for letting me know.", Intent.THIRD_PARTY)], speakers=["someone_else"]
    )
    agent = await _agent(llm, tmp_path)
    reply = await agent.handle_text("I'm her husband, she's not home.")
    assert reply.closed and reply.outcome == CallOutcome.THIRD_PARTY
    assert "goodbye" in reply.response_text.lower()  # a farewell is guaranteed


async def test_stop_while_verifying_is_honoured(tmp_path):
    llm = FakeLLMAdapter([_identity(), _turn("Understood.", Intent.STOP)])
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes.")
    reply = await agent.handle_text("Stop calling me.")
    assert reply.closed and reply.outcome == CallOutcome.STOP_REQUESTED


async def test_verifier_given_in_the_first_reply_is_checked_at_once(tmp_path):
    llm = FakeLLMAdapter(
        [_turn("Thanks.", identity_confirmed=True, verification_value="4821"), _disclosure()]
    )
    agent = await _agent(llm, tmp_path)
    reply = await agent.handle_text("Yes, this is Asha, the last four are four eight two one.")
    assert agent.state.phase == CallPhase.VERIFIED
    assert "₹4,250" in reply.response_text


async def test_three_refusals_to_verify_close_politely(tmp_path):
    llm = FakeLLMAdapter(
        [
            _identity(),
            _turn("It protects your account.", Intent.DECLINE),
            _turn("Okay.", Intent.DECLINE),
            _turn("Okay.", Intent.DECLINE),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes.")
    first = await agent.handle_text("I won't share that.")
    assert not first.closed
    assert first.response_text.rstrip().endswith("?")  # still asks for the verifier
    second = await agent.handle_text("No.")
    assert not second.closed
    third = await agent.handle_text("No, I said no.")
    assert third.closed and third.outcome == CallOutcome.VERIFICATION_DECLINED
    assert agent.final_outcome is not None and not agent.final_outcome.verified


# ---- promise to pay ---------------------------------------------------------------------


async def test_promise_is_read_back_before_it_is_recorded(tmp_path):
    agent, _ = await _verified_agent(
        tmp_path, _turn("Great.", Intent.PROMISE_TO_PAY, promise_date=date(2026, 12, 20))
    )
    reply = await agent.handle_text("I'll pay on 20 December.")
    assert not reply.closed
    assert "20 December 2026" in reply.response_text and reply.response_text.endswith("?")
    done = await agent.handle_text("Yes.")
    assert done.outcome == CallOutcome.PROMISE_TO_PAY
    assert agent.final_outcome.promise_to_pay_date == date(2026, 12, 20)


async def test_model_date_is_used_when_the_caller_gave_no_explicit_date(tmp_path):
    agent, _ = await _verified_agent(
        tmp_path, _turn("Sure.", Intent.PROMISE_TO_PAY, promise_date=date(2026, 12, 20))
    )
    reply = await agent.handle_text("I'll pay it on time.")
    assert "20 December 2026" in reply.response_text


async def test_callers_explicit_date_wins_over_model_arithmetic(tmp_path):
    agent, _ = await _verified_agent(
        tmp_path, _turn("Sure.", Intent.PROMISE_TO_PAY, promise_date=date(2026, 12, 17))
    )
    reply = await agent.handle_text("I'll pay next Friday.")  # the 12th is a Saturday
    assert "18 December 2026" in reply.response_text


async def test_past_promise_date_is_rejected(tmp_path):
    agent, llm = await _verified_agent(
        tmp_path, _turn("Okay.", Intent.PROMISE_TO_PAY, promise_date=date(2026, 12, 1))
    )
    reply = await agent.handle_text("I'll pay it then.")  # no explicit date: the model's
    assert llm.asked[-1] == (Ask.PAST_DAY, "Okay.", "1 December 2026")
    assert "[past_day" in reply.response_text
    assert agent.state.pending_date_candidate is None


async def test_yes_without_a_date_asks_for_the_date_and_never_loops(tmp_path):
    # "Yes." to "What date…?" answers nothing: it is read by the model, not as a yes/no.
    agent, _ = await _verified_agent(
        tmp_path,
        _turn("Okay.", Intent.PROMISE_TO_PAY),
        _turn("Okay.", Intent.AFFIRM),
        _turn("Okay.", Intent.AFFIRM),
        _turn("Okay.", Intent.AFFIRM),
    )
    first = await agent.handle_text("I'll pay.")
    assert "[promised_day]" in first.response_text
    second = await agent.handle_text("Yes.")
    assert not second.closed and "[promised_day]" in second.response_text
    third = await agent.handle_text("Yes.")
    assert not third.closed  # asked once more
    fourth = await agent.handle_text("Yes.")
    assert fourth.closed and fourth.outcome == CallOutcome.INFORMATION_UNCLEAR


async def test_hardship_during_the_read_back_is_not_taken_as_a_no(tmp_path):
    agent, _ = await _verified_agent(
        tmp_path,
        _turn("Thanks.", Intent.PROMISE_TO_PAY, promise_date=date(2026, 12, 20)),
        _turn("I'm sorry to hear that. Our team will reach out.", Intent.HARDSHIP),
    )
    await agent.handle_text("I'll pay on 20 December.")
    reply = await agent.handle_text("Actually no, I just lost my job, I can't pay at all.")
    assert reply.outcome == CallOutcome.ESCALATED
    assert agent.final_outcome.escalation_reason == "hardship"
    assert agent.final_outcome.promise_to_pay_date is None


async def test_caller_can_correct_the_read_back_date(tmp_path):
    agent, _ = await _verified_agent(
        tmp_path,
        _turn("Thanks.", Intent.PROMISE_TO_PAY, promise_date=date(2026, 12, 20)),
        _turn("Sure.", Intent.PROMISE_TO_PAY, promise_date=date(2026, 12, 22)),
    )
    await agent.handle_text("I'll pay on 20 December.")
    reply = await agent.handle_text("No, make it the 22nd of December.")
    assert "22 December 2026" in reply.response_text
    await agent.handle_text("Yes.")
    assert agent.final_outcome.promise_to_pay_date == date(2026, 12, 22)


# ---- other verified outcomes ------------------------------------------------------------


async def test_already_paid_is_recorded_without_escalation(tmp_path):
    agent, _ = await _verified_agent(
        tmp_path, _turn("Thanks for letting me know. Goodbye.", Intent.ALREADY_PAID)
    )
    reply = await agent.handle_text("I already paid this on the 8th.")
    assert reply.outcome == CallOutcome.ALREADY_PAID
    assert not agent.final_outcome.escalate_to_human


async def test_one_refusal_gets_an_offer_and_a_second_is_respected(tmp_path):
    agent, _ = await _verified_agent(
        tmp_path,
        _turn("I understand. Would a later date work?", Intent.REFUSE_TO_PAY),
        _turn("Understood. Goodbye.", Intent.REFUSE_TO_PAY),
    )
    first = await agent.handle_text("I'm not paying.")
    assert not first.closed
    second = await agent.handle_text("I said no.")
    assert second.outcome == CallOutcome.REFUSED_TO_PAY
    assert agent.final_outcome.promise_to_pay_date is None
    assert not agent.final_outcome.escalate_to_human


async def test_disclosure_that_claims_a_payment_falls_back_to_the_template(tmp_path):
    llm = FakeLLMAdapter(
        [
            _identity(),
            _verifier(),
            _turn("Thanks. You've paid your EMI of ₹4,250 on 5 December 2026."),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes.")
    reply = await agent.handle_text("Four eight two one.")
    assert "You've paid" not in reply.response_text
    assert "was due on 5 December 2026" in reply.response_text


# ---- barge-in ---------------------------------------------------------------------------


def _final(agent: TextCallAgent, text: str) -> TranscriptEvent:
    return TranscriptEvent(
        call_id=agent.state.call_id, utterance_id=uuid4(), is_final=True, text=text
    )


async def test_unheard_turn_without_side_effects_is_undone(tmp_path):
    llm = FakeLLMAdapter([_identity(), _identity()])
    agent = await _agent(llm, tmp_path)
    event = _final(agent, "Yes.")
    await agent.handle_transcript(event, on_response_chunk=_Speech())
    assert agent.state.phase == CallPhase.VERIFYING
    # The reply finished but never played: it is kept and marked, state stays.
    agent.interrupted(event.utterance_id, audio_started=False)
    assert agent.state.recent_turns[-1].text.endswith(NOT_HEARD_MARKER)
    assert agent.state.phase == CallPhase.VERIFYING


async def test_verifier_check_is_never_undone_by_an_interruption(tmp_path):
    """Interrupting must not give extra verification attempts."""
    llm = FakeLLMAdapter([_identity(), _verifier("1111"), _turn("That didn't match.")])
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes.")
    event = _final(agent, "One one one one.")
    agent._begin_turn(str(event.utterance_id))  # simulate the supervisor's turn start
    await agent._handle_caller_text(event.text, None)
    assert agent.state.verification_attempts == 1
    agent._turn_completed = False  # as if cancelled mid-reply
    agent.interrupted(event.utterance_id, audio_started=False)
    assert agent.state.verification_attempts == 1


# ---- yes/no answers, paying today, closings ----------------------------------------------


async def _verified_agent_with_answers(tmp_path, answers, *more):
    llm = FakeLLMAdapter([_identity(), _verifier(), _disclosure(), *more], answers=answers)
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, this is Asha.")
    await agent.handle_text("Four eight two one.")
    return agent, llm


async def test_consent_worded_as_a_link_request_sends_the_link(tmp_path):
    """ "Go ahead and send it" is about the link (intent) and is also a yes (answer)."""
    agent, llm = await _verified_agent_with_answers(
        tmp_path,
        ["yes"],
        _turn("Sure.", Intent.PAYMENT_LINK_REQUESTED),
        _turn("Okay.", Intent.PAYMENT_LINK_REQUESTED),
    )
    await agent.handle_text("Can you send me a payment link?")
    reply = await agent.handle_text("Umm, sure, go ahead and send it.")
    assert llm.interpret_contexts[-1].awaiting_answer
    assert reply.outcome == CallOutcome.PAYMENT_LINK_SENT


async def test_caller_hears_a_holding_line_while_the_link_tool_runs(tmp_path):
    """A slow payment-link tool must not leave dead air: the holding line streams first."""

    class _SlowTool(FakePaymentLinkTool):
        def __init__(self, speech) -> None:
            super().__init__()
            self.speech = speech
            self.heard_before_result = ""

        async def create_payment_link(self, request):
            self.heard_before_result = self.speech.text
            return await super().create_payment_link(request)

    agent, _ = await _verified_agent_with_answers(
        tmp_path,
        ["yes"],
        _turn("Sure.", Intent.PAYMENT_LINK_REQUESTED),
        _turn("Okay.", Intent.AFFIRM),
    )
    speech = _Speech()
    tool = _SlowTool(speech)
    agent._payment_link_tool = tool
    await agent.handle_text("Can you send me a payment link?")
    reply = await agent.handle_text("Yes, send it.", on_response_chunk=speech)
    assert reply.outcome == CallOutcome.PAYMENT_LINK_SENT
    assert tool.heard_before_result.strip() == "Okay. One moment while I create the link."
    assert "sent successfully" in speech.text


async def _link_agent(tmp_path, delay: float):
    agent, _ = await _verified_agent_with_answers(
        tmp_path,
        ["yes"],
        _turn("Sure.", Intent.PAYMENT_LINK_REQUESTED),
        _turn("Okay.", Intent.AFFIRM),
    )
    agent._payment_link_tool = FakePaymentLinkTool(delay_seconds=delay)
    agent._tool_progress_after = 0.05
    agent._tool_timeout = 0.3
    await agent.handle_text("Can you send me a payment link?")
    return agent


async def test_a_slow_tool_gets_a_second_line_instead_of_silence(tmp_path):
    agent = await _link_agent(tmp_path, delay=0.15)
    speech = _Speech()
    reply = await agent.handle_text("Yes, send it.", on_response_chunk=speech)
    assert reply.outcome == CallOutcome.PAYMENT_LINK_SENT
    assert "One moment while I create the link." in speech.text
    assert "taking a little longer than usual" in speech.text
    assert speech.text.endswith("sent successfully. Goodbye.")


async def test_a_tool_that_hangs_times_out_and_the_caller_is_told(tmp_path):
    agent = await _link_agent(tmp_path, delay=5)
    speech = _Speech()
    reply = await agent.handle_text("Yes, send it.", on_response_chunk=speech)
    assert not reply.closed
    assert agent.state.payment_link_status.value == "failed"
    assert "taking a little longer than usual" in speech.text
    assert "sent successfully" not in speech.text


async def test_mock_payment_tool_can_simulate_service_latency():
    import time

    from emi_agent.domain import PaymentLinkRequest

    tool = FakePaymentLinkTool(delay_seconds=0.05)
    started = time.perf_counter()
    result = await tool.create_payment_link(
        PaymentLinkRequest(
            call_id=uuid4(), borrower_id="demo-0001", idempotency_key="k", consent_confirmed=True
        )
    )
    assert result.succeeded and time.perf_counter() - started >= 0.05


async def test_refusal_worded_as_a_link_request_declines_the_link(tmp_path):
    agent, _ = await _verified_agent_with_answers(
        tmp_path,
        ["no"],
        _turn("Sure.", Intent.PAYMENT_LINK_REQUESTED),
        _turn("Okay.", Intent.PAYMENT_LINK_REQUESTED),
    )
    await agent.handle_text("Can you send me a payment link?")
    reply = await agent.handle_text("Actually no, don't send it, I'll use the app.")
    assert not reply.closed
    assert agent.state.awaiting_confirmation is None
    assert agent.state.payment_link_status != "sent"
    assert "won't send" in reply.response_text


async def test_a_no_that_raises_hardship_is_routed_as_hardship(tmp_path):
    agent, _ = await _verified_agent_with_answers(
        tmp_path,
        ["no"],
        _turn("Sure.", Intent.PAYMENT_LINK_REQUESTED),
        _turn("I'm sorry to hear that.", Intent.HARDSHIP),
    )
    await agent.handle_text("Send me a link.")
    reply = await agent.handle_text("No, I lost my job, I can't pay anything.")
    assert reply.outcome == CallOutcome.ESCALATED
    assert agent.final_outcome.escalation_reason == "hardship"


async def test_paying_today_offers_a_link_first(tmp_path):
    agent, _ = await _verified_agent_with_answers(
        tmp_path,
        ["yes"],
        _turn("Great.", Intent.PROMISE_TO_PAY, promise_date=date(2026, 12, 12)),
        _turn("Okay.", Intent.AFFIRM),
    )
    offer = await agent.handle_text("I want to clear it today itself.")
    assert "payment link" in offer.response_text and offer.response_text.endswith("yes or no.")
    reply = await agent.handle_text("Yes, send it.")
    assert reply.outcome == CallOutcome.PAYMENT_LINK_SENT


async def test_paying_today_without_a_link_reads_back_today(tmp_path):
    agent, _ = await _verified_agent_with_answers(
        tmp_path,
        ["no"],
        _turn("Great.", Intent.PROMISE_TO_PAY, promise_date=date(2026, 12, 12)),
        _turn("Okay.", Intent.DECLINE),
    )
    await agent.handle_text("I'll pay today.")
    readback = await agent.handle_text("No, I'll do it from my bank app.")
    assert "12 December 2026" in readback.response_text and not readback.closed
    done = await agent.handle_text("Yes.")
    assert done.outcome == CallOutcome.PROMISE_TO_PAY
    assert agent.final_outcome.promise_to_pay_date == date(2026, 12, 12)


async def test_model_picks_the_promise_date_among_several_dates_said(tmp_path):
    agent, _ = await _verified_agent(
        tmp_path, _turn("Okay.", Intent.PROMISE_TO_PAY, promise_date=date(2026, 12, 18))
    )
    reply = await agent.handle_text("My salary comes on the 15th, so I'll pay by the 18th.")
    assert "18 December 2026" in reply.response_text


async def test_model_date_not_among_the_dates_said_is_not_used(tmp_path):
    agent, _ = await _verified_agent(
        tmp_path, _turn("Okay.", Intent.PROMISE_TO_PAY, promise_date=date(2026, 12, 19))
    )
    reply = await agent.handle_text("My salary comes on the 15th, so I'll pay by the 18th.")
    assert "19 December" not in reply.response_text
    assert agent.state.pending_date_candidate is None


async def test_asking_if_it_is_a_bot_is_always_answered_honestly(tmp_path):
    llm = FakeLLMAdapter(
        [_turn("I'm Priya from Lumen Finance. Am I speaking with Asha?", Intent.QUESTION)],
        automated_questions=[1],
    )
    agent = await _agent(llm, tmp_path)
    speech = _Speech()
    await agent.handle_text("Wait, am I talking to an AI?", on_response_chunk=speech)
    assert "I'm an automated AI assistant, not a person." in speech.text


async def test_bot_answer_is_in_the_reply_text_when_nothing_streams(tmp_path):
    llm = FakeLLMAdapter(
        [_turn("Am I speaking with Asha?", Intent.QUESTION)], automated_questions=[1]
    )
    agent = await _agent(llm, tmp_path)
    reply = await agent.handle_text("Are you a real person?")
    assert reply.response_text.startswith("I'm an automated AI assistant, not a person.")


async def test_bot_answer_is_not_repeated_on_the_very_next_turn(tmp_path):
    llm = FakeLLMAdapter(
        [_turn("Am I speaking with Asha?", Intent.QUESTION), _identity()],
        automated_questions=[1, 2],
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Are you a real person?")
    speech = _Speech()
    await agent.handle_text("Okay. Yes, this is Asha.", on_response_chunk=speech)
    assert "automated" not in speech.text


async def test_busy_borrower_asking_for_a_time_gets_a_callback_not_a_third_party_close(tmp_path):
    llm = FakeLLMAdapter([_turn("Sure.", Intent.CALLBACK_REQUESTED)])
    agent = await _agent(llm, tmp_path)
    reply = await agent.handle_text("Yes but I'm in a meeting, call me tomorrow at 5 pm.")
    assert not reply.closed
    assert "13 December 2026" in reply.response_text and "5:00 PM" in reply.response_text


async def test_borrower_who_says_it_is_them_is_never_closed_as_a_third_party(tmp_path):
    """The model mislabelled "Speaking, but I'm busy" as third_party; its own speaker reading
    says the borrower is on the line, so the call is not closed."""
    llm = FakeLLMAdapter([_turn("Okay.", Intent.THIRD_PARTY)], speakers=["contact"])
    agent = await _agent(llm, tmp_path)
    reply = await agent.handle_text("Speaking, but I'm busy right now, call later.")
    assert not reply.closed
    assert agent.state.awaiting_confirmation == "callback_date"


async def test_third_party_reading_is_kept_when_someone_else_is_speaking(tmp_path):
    llm = FakeLLMAdapter([_turn("Thanks.", Intent.THIRD_PARTY)], speakers=["someone_else"])
    agent = await _agent(llm, tmp_path)
    reply = await agent.handle_text("He's at work, I'm his father.")
    assert reply.outcome == CallOutcome.THIRD_PARTY


async def test_spoken_hindi_date_of_birth_is_read_by_the_application(tmp_path):
    ravi = BORROWERS[1]  # dob 1988-04-12
    llm = FakeLLMAdapter(
        [
            _identity(),
            _turn("Thanks.", Intent.VERIFIER, verification_value="1989-04-12"),  # model misread
            _turn("धन्यवाद। आपकी EMI ₹1,899 है, जिसकी तारीख 3 दिसंबर 2026 थी।"),
        ]
    )
    agent = await _agent(llm, tmp_path, borrower=ravi)
    await agent.handle_text("हाँ जी, बोल रहा हूँ।")
    await agent.handle_text("बारह अप्रैल उन्नीस सौ अठासी।")
    assert agent.state.phase in {CallPhase.VERIFIED, CallPhase.INTENT}
    assert agent.state.verification_attempts == 1


async def test_malformed_understanding_asks_again_without_a_second_model_call(tmp_path):
    from emi_agent.ports import InvalidModelOutput

    class _Malformed(FakeLLMAdapter):
        async def interpret(self, context):
            self.interpret_calls += 1
            raise InvalidModelOutput("bad json")

    llm = _Malformed()
    agent = await _agent(llm, tmp_path)
    reply = await agent.handle_text("Yes, this is Asha.")
    assert not reply.closed
    assert "Sorry, I didn't quite catch that." in reply.response_text
    assert llm.interpret_calls == 1


async def test_a_wary_caller_is_not_closed_as_a_wrong_number(tmp_path):
    """Will not say who they are: told why, asked again, closed politely only at the third
    refusal, and recorded as declined, not as a wrong number."""
    llm = FakeLLMAdapter(
        [
            _turn("Okay.", Intent.WRONG_NUMBER),  # misread, but nobody said it is not them
            _turn("Okay.", Intent.DECLINE),
            _turn("Okay.", Intent.DECLINE),
        ],
        speakers=["unclear", "unclear", "unclear"],
    )
    agent = await _agent(llm, tmp_path)
    first = await agent.handle_text("It depends, why are you calling me?")
    assert not first.closed
    second = await agent.handle_text("I'm not revealing any details.")
    assert not second.closed
    assert second.response_text.endswith("Am I speaking with Asha Nair?")
    third = await agent.handle_text("I said I'm not telling you anything.")
    assert third.closed and third.outcome == CallOutcome.VERIFICATION_DECLINED


async def test_refusals_before_confirming_do_not_count_against_the_verifier(tmp_path):
    llm = FakeLLMAdapter(
        [_turn("Okay.", Intent.DECLINE), _turn("Okay.", Intent.DECLINE), _identity()],
        speakers=["unclear", "unclear", "contact"],
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Why should I say?")
    await agent.handle_text("Not telling you.")
    reply = await agent.handle_text("Fine, it's me.")
    assert not reply.closed and agent.state.phase == CallPhase.VERIFYING
    assert agent.state.verification_declines == 0


async def test_disclosure_that_promises_to_send_something_falls_back_to_the_template(tmp_path):
    llm = FakeLLMAdapter(
        [
            _identity(),
            _verifier(),
            _turn("Your EMI of ₹4,250 was due on 5 December 2026. We'll send you a link."),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes.")
    reply = await agent.handle_text("Four eight two one.")
    assert "link" not in reply.response_text
    assert "was due on 5 December 2026" in reply.response_text


async def test_someone_else_mid_verification_hears_no_request_to_verify(tmp_path):
    llm = FakeLLMAdapter(
        [
            _identity(),
            _verifier("3643"),
            _turn(
                "Of course.",
                Intent.THIRD_PARTY,
            ),
        ],
        speakers=["contact", "someone_else"],
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, who's this?")
    await agent.handle_text("Three six four three.")
    speech = _Speech()
    reply = await agent.handle_text("This isn't Asha, I'm her brother.", on_response_chunk=speech)
    assert reply.closed and reply.outcome == CallOutcome.THIRD_PARTY
    assert "verify" not in speech.text
    assert speech.text.endswith("we'll get in touch with them directly. Goodbye.")
    assert speech.text.count("Goodbye") == 1


@pytest.mark.parametrize("label", [Intent.WRONG_NUMBER, Intent.THIRD_PARTY])
@pytest.mark.parametrize("speaker", ["contact", "unclear"])
async def test_a_wary_caller_mid_verification_is_not_hung_up_on(tmp_path, label, speaker):
    """Live call: "No. How do I know that you're from Lumen Finance?" ended as a wrong number
    although the caller had just confirmed their name."""
    llm = FakeLLMAdapter(
        [_identity(), _turn("That's sensible to ask.", label)], speakers=["contact", speaker]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes. Who's speaking?")
    reply = await agent.handle_text("No. How do I know that you're from Lumen Finance?")
    assert not reply.closed and agent.final_outcome is None
    assert agent.state.phase == CallPhase.VERIFYING
    assert "wrong number" not in reply.response_text
    assert agent.state.verification_attempts == 0


@pytest.mark.parametrize(
    ("second", "expected"),
    [
        ({"wrong_number": False, "not_contact": False}, (Intent.THIRD_PARTY, "contact")),
        ({"wrong_number": True, "not_contact": True}, (Intent.WRONG_NUMBER, "someone_else")),
        ({"wrong_number": False, "not_contact": True}, (Intent.THIRD_PARTY, "someone_else")),
    ],
)
async def test_the_model_is_asked_who_is_speaking_before_a_wrong_number(second, expected):
    from emi_agent.adapters.ollama import OllamaAdapter

    rest = {
        "verifier_value": None,
        "promise_date": None,
        "callback_at": None,
        "summary": "x",
        "contact_died": False,
    }
    answers = [{"intent": "wrong_number"}, second]
    phases = []

    class _Scripted(OllamaAdapter):
        async def _request(self, user_payload, schema, **kwargs):
            phases.append("not_contact" in schema["properties"])
            return json.dumps(rest | answers.pop(0)), {}

    context = AgentContext(
        call_id=uuid4(),
        phase=CallPhase.VERIFYING,
        verified=False,
        language=Language.EN_IN,
        contact_name="Asha Nair",
        current_transcript="No. How do I know that you're from Lumen Finance?",
    )
    read = await _Scripted(base_url="http://test", model="m").interpret(context)
    assert (read.intent, read.speaker) == expected
    assert phases == [False, True]


async def test_a_discount_request_is_passed_to_the_team_not_looped(tmp_path):
    agent, _ = await _verified_agent(
        tmp_path, _turn("Our team can look at the request.", Intent.CONCESSION_REQUEST)
    )
    reply = await agent.handle_text("Please just give me some discount.")
    assert reply.closed and reply.outcome == CallOutcome.ESCALATED
    assert agent.final_outcome.escalation_reason == "concession_request"
    assert agent.final_outcome.escalate_to_human


async def test_a_reported_death_gets_condolences_and_a_person_not_direct_contact(tmp_path):
    llm = FakeLLMAdapter([_turn("Okay.", Intent.THIRD_PARTY)], speakers=["someone_else"])
    interpret = llm.interpret

    async def died(context):
        return (await interpret(context)).model_copy(update={"contact_died": True})

    llm.interpret = died
    agent = await _agent(llm, tmp_path)
    reply = await agent.handle_text("She passed away in October, I'm her husband.")
    assert reply.closed and reply.outcome == CallOutcome.THIRD_PARTY
    assert "sorry for your loss" in reply.response_text
    assert "directly" not in reply.response_text and "Asha" not in reply.response_text
    assert agent.final_outcome.escalate_to_human
    assert agent.final_outcome.escalation_reason == "borrower_reported_deceased"


async def test_a_death_labelled_wrong_number_still_gets_condolences(tmp_path):
    llm = FakeLLMAdapter([_turn("Okay.", Intent.WRONG_NUMBER)], speakers=["someone_else"])
    interpret = llm.interpret

    async def died(context):
        return (await interpret(context)).model_copy(update={"contact_died": True})

    llm.interpret = died
    agent = await _agent(llm, tmp_path)
    reply = await agent.handle_text("She passed away last month.")
    assert reply.outcome == CallOutcome.THIRD_PARTY
    assert agent.final_outcome.escalate_to_human


async def test_an_unclear_answer_repeats_the_date_once_instead_of_forgetting_it(tmp_path):
    agent, _ = await _verified_agent(
        tmp_path,
        _turn("Okay.", Intent.PROMISE_TO_PAY, promise_date=date(2026, 12, 20)),
        _turn("I'm here. Is 20 December 2026 all right?", Intent.OTHER),
        _turn("Sure.", Intent.OTHER),
    )
    await agent.handle_text("I'll pay on 20 December.")
    again = await agent.handle_text("Hello? Are you there?")
    assert "20 December 2026" in again.response_text
    assert agent.state.pending_date_candidate == date(2026, 12, 20)
    # Only once: a second unclear answer goes back to the open question, never a loop.
    await agent.handle_text("The line is breaking up.")
    assert agent.state.pending_date_candidate is None


async def test_a_caller_who_says_goodbye_twice_is_let_go(tmp_path):
    agent, llm = await _verified_agent(
        tmp_path, _turn("Okay.", Intent.OTHER), _turn("Okay.", Intent.OTHER)
    )
    interpret = llm.interpret

    async def goodbye(context):
        return (await interpret(context)).model_copy(update={"says_goodbye": True})

    llm.interpret = goodbye
    first = await agent.handle_text("Thanks then, I'm hanging up.")
    second = await agent.handle_text("As I said, bye now.")
    assert not first.closed and second.closed
    assert second.outcome == CallOutcome.INFORMATION_UNCLEAR
    assert "Goodbye" in second.response_text and "?" not in second.response_text


@pytest.mark.parametrize("label", [Intent.WRONG_NUMBER, Intent.THIRD_PARTY])
async def test_a_verified_caller_who_mentions_someone_else_is_not_hung_up_on(tmp_path, label):
    llm = FakeLLMAdapter(
        [
            _turn("Thank you.", identity_confirmed=True),
            _turn("Thank you.", verification_value="4821"),
            _turn("Your EMI of ₹4,250 was due on 5 December 2026."),
            _turn("I can only talk about your own account here.", label),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes.")
    await agent.handle_text("4821")
    reply = await agent.handle_text("My friend is here, can you check her account?")
    assert not reply.closed and reply.outcome is None


def test_who_is_speaking_is_not_a_choice_once_the_caller_is_verified():
    schema = for_verified_caller(INTERPRET_SCHEMA)
    labels = schema["properties"]["intent"]["enum"]
    assert "third_party" not in labels and "wrong_number" not in labels
    assert "third_party" in INTERPRET_SCHEMA["properties"]["intent"]["enum"]


async def _asked_for_a_callback(tmp_path, *turns):
    agent, _ = await _verified_agent(
        tmp_path, *[_turn("Of course.", Intent.CALLBACK_REQUESTED) for _ in turns]
    )
    for said in turns:
        reply = await agent.handle_text(said)
    return agent, reply


@pytest.mark.parametrize(
    "said", ["Maybe December first two thousand twenty six.", "December one, two thirty PM."]
)
async def test_a_callback_day_that_has_passed_is_said_to_have_passed(tmp_path, said):
    _, reply = await _asked_for_a_callback(tmp_path, said)
    assert "[callback_past 1 December 2026]" in reply.response_text


async def test_a_callback_time_in_words_is_not_asked_for_again(tmp_path):
    _, reply = await _asked_for_a_callback(
        tmp_path, "Call me on twenty eighth of December, maybe two thirty PM."
    )
    assert "28 December 2026 at 2:30 PM" in reply.response_text


async def test_words_that_say_no_time_do_not_confirm_the_callback(tmp_path):
    when = datetime(2026, 12, 28, 14, 30, tzinfo=ZoneInfo("Asia/Kolkata"))
    agent, _ = await _verified_agent(
        tmp_path,
        _turn("Sure.", Intent.CALLBACK_REQUESTED),
        _turn("I didn't catch that.", Intent.CALLBACK_REQUESTED, callback_at=when),
    )
    await agent.handle_text("Call me on 28 December at 2:30 PM.")
    reply = await agent.handle_text("I set them to PPM already.")
    assert not reply.closed
    assert "28 December 2026 at 2:30 PM" in reply.response_text


@pytest.mark.parametrize(
    ("said", "fewer"),
    [
        ("It's four eighty one.", True),
        ("forty eight twenty one", False),
        ("double four one", False),
        ("four eight two one", False),
    ],
)
def test_three_digits_said_in_tens_are_not_a_wrong_answer(said, fewer):
    assert says_fewer_than_four_digits(said) is fewer


async def test_a_new_time_read_by_the_model_is_taken_over(tmp_path):
    later = datetime(2026, 12, 28, 16, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    agent, _ = await _verified_agent(
        tmp_path,
        _turn("Sure.", Intent.CALLBACK_REQUESTED),
        _turn("Okay.", Intent.CALLBACK_REQUESTED, callback_at=later),
    )
    await agent.handle_text("Call me on 28 December at 2:30 PM.")
    reply = await agent.handle_text("Can you make it 4 PM instead?")
    assert "28 December 2026 at 4:00 PM" in reply.response_text and not reply.closed


async def test_the_date_waiting_for_a_yes_is_never_asked_for_from_scratch(tmp_path):
    """Live call: "Today. I'll do it today." to "you'll pay on 13 December?" got "What date do
    you expect to pay?" three times, then the call was closed."""
    agent, _ = await _verified_agent(
        tmp_path,
        _turn("Sure.", Intent.PROMISE_TO_PAY),
        _turn("Is the 20th all right?", Intent.OTHER),
    )
    await agent.handle_text("I'll pay on 20 December.")
    reply = await agent.handle_text("The twentieth of December, like I said.")
    assert "What date" not in reply.response_text
    assert agent.state.pending_date_candidate == date(2026, 12, 20)


async def test_saying_today_again_instead_of_answering_about_the_link_keeps_the_day(tmp_path):
    agent, _ = await _verified_agent(
        tmp_path,
        _turn("Great.", Intent.PROMISE_TO_PAY),
        _turn("Okay.", Intent.PROMISE_TO_PAY),
    )
    await agent.handle_text("I'll pay it today.")
    reply = await agent.handle_text("I told you, today.")
    assert "you'll pay on 12 December 2026" in reply.response_text
    done = await agent.handle_text("Yes.")
    assert done.outcome == CallOutcome.PROMISE_TO_PAY
