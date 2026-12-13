"""Parallel turns: the reply (a lead-in) starts while the caller's words are being understood.

The lead-in uses the previous turn's understanding; the application routes on this turn's and
always speaks its own line after the lead-in.
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest

from emi_agent.adapters.fakes import (
    FakeBorrowerRepository,
    FakeCallRepository,
    FakeLLMAdapter,
    FakePaymentLinkTool,
)
from emi_agent.adapters.ollama import OllamaAdapter
from emi_agent.adapters.ollama_prompts import verifying_reply_system
from emi_agent.application.session import open_call_session
from emi_agent.application.text_agent import _VERIFYING_DROP, TextCallAgent, _QuestionFilter
from emi_agent.domain import (
    BorrowerRecord,
    CallOutcome,
    CallPhase,
    Decision,
    Intent,
    TranscriptEvent,
)
from emi_agent.persistence.outbox import JsonlOutbox

ROOT = Path(__file__).resolve().parents[1]
BORROWERS = [
    BorrowerRecord.model_validate(row)
    for row in json.loads((ROOT / "data" / "borrowers.json").read_text(encoding="utf-8"))
]
ASHA = BORROWERS[0]  # last4 4821


async def _agent(llm, tmp_path) -> TextCallAgent:
    repo = FakeCallRepository()
    session = await open_call_session(
        FakeBorrowerRepository(BORROWERS),
        repo,
        borrower_id=ASHA.borrower_id,
        call_id=uuid4(),
        started_at=datetime(2026, 12, 12, 10, tzinfo=UTC),
        language=ASHA.preferred_language,
        provider="fake",
        model="fake",
        prompt_version="test",
    )
    agent = TextCallAgent(
        session,
        llm,
        FakePaymentLinkTool(),
        repo,
        JsonlOutbox(tmp_path / "outbox.jsonl"),
        parallel_reply=True,
    )
    await agent.start()
    return agent


def _turn(text: str = "Okay.", intent: Intent = Intent.OTHER, **fields) -> Decision:
    return Decision(response_text=text, intent=intent, **fields)


class _Speech:
    def __init__(self) -> None:
        self.chunks: list[str] = []

    async def __call__(self, chunk: str) -> None:
        self.chunks.append(chunk)

    @property
    def text(self) -> str:
        return "".join(self.chunks).strip()


async def _verified(tmp_path, *more: Decision) -> tuple[TextCallAgent, FakeLLMAdapter]:
    llm = FakeLLMAdapter(
        [
            _turn("Thanks for confirming.", identity_confirmed=True),
            _turn("Thanks.", verification_value="4821"),
            _turn("Your EMI of ₹4,250 was due on 5 December 2026."),
            *more,
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, this is Asha.")
    await agent.handle_text("Four eight two one.")
    assert agent.state.phase == CallPhase.VERIFIED
    return agent, llm


async def test_reply_is_spoken_before_the_understanding_arrives(tmp_path):
    """The caller hears the lead-in while the understand step is still running."""
    release = asyncio.Event()
    heard_while_understanding: list[str] = []

    class _SlowUnderstanding(FakeLLMAdapter):
        async def interpret(self, context):
            await release.wait()
            return await super().interpret(context)

    # The lead-in runs first here, so it takes the first scripted reply.
    llm = _SlowUnderstanding(
        [_turn("Thanks for confirming."), _turn("Okay.", identity_confirmed=True)]
    )
    agent = await _agent(llm, tmp_path)

    async def speech(chunk: str) -> None:
        if not release.is_set():
            heard_while_understanding.append(chunk)

    turn = asyncio.create_task(agent.handle_text("Yes, this is Asha.", on_response_chunk=speech))
    for _ in range(50):
        if heard_while_understanding:
            break
        await asyncio.sleep(0)
    release.set()
    reply = await turn
    assert "".join(heard_while_understanding).strip() == "Thanks for confirming."
    assert reply.response_text.endswith("last four digits of your Lumen Finance account number?")
    assert agent.state.phase == CallPhase.VERIFYING


async def test_lead_in_sees_recent_turns_with_the_callers_own_words(tmp_path):
    agent, llm = await _verified(
        tmp_path,
        _turn("Of course.", Intent.QUESTION),
        _turn("Sure.", Intent.QUESTION),
    )
    await agent.handle_text("Who won the match?")
    await agent.handle_text("Sorry, what was that?")
    lead_in = llm.contexts[-1]
    assert lead_in.lead_in and lead_in.understanding is None
    earlier = lead_in.earlier_turns
    assert [turn["caller_said"] for turn in earlier] == [
        "Yes, this is Asha.",
        "Four eight two one.",
        "Who won the match?",
    ]
    assert earlier[-1]["intent"] == "question"


async def test_only_the_last_few_turns_are_kept(tmp_path):
    agent, llm = await _verified(tmp_path, *[_turn("Okay.", Intent.QUESTION) for _ in range(5)])
    for index in range(5):
        await agent.handle_text(f"Question {index}?")
    context = llm.contexts[-1]
    assert len(context.earlier_turns) == 4
    assert len(context.recent_turns) <= 12  # six turns word for word, the rest summed up
    assert context.summary_so_far is None or "Yes, this is Asha." in context.summary_so_far


async def test_a_long_call_gets_a_running_summary_of_its_older_turns(tmp_path):
    agent, llm = await _verified(tmp_path, *[_turn("Okay.", Intent.QUESTION) for _ in range(8)])
    for index in range(8):
        await agent.handle_text(f"Question {index}?")
    context = llm.contexts[-1]
    assert len(context.recent_turns) == 12
    assert "Yes, this is Asha." in context.summary_so_far
    assert "Question 6?" not in context.summary_so_far


async def test_an_undone_turn_is_dropped_but_a_heard_one_is_kept(tmp_path):
    agent, _ = await _verified(
        tmp_path, _turn("Of course.", Intent.QUESTION), _turn("Sure.", Intent.QUESTION)
    )
    agent._begin_turn("u1")
    await agent._handle_caller_text("What was the amount?", None)
    heard = list(agent._understood_turns)
    agent.interrupted("u1", audio_started=True)  # heard, then cut off: kept
    assert agent._understood_turns == heard
    agent._begin_turn("u2")
    await agent._handle_caller_text("And the date", None)
    agent._turn_completed = False
    agent.interrupted("u2", audio_started=False)  # nothing heard: undone, words carried over
    assert agent._understood_turns == heard


def test_lead_in_payload_says_the_application_speaks_next():
    from emi_agent.domain import AgentContext

    context = AgentContext(
        call_id=uuid4(),
        phase=CallPhase.OPENING,
        verified=False,
        language=ASHA.preferred_language,
        current_transcript="Who wants to know?",
        lead_in=True,
        earlier_turns=[
            {
                "caller_said": "Who is this?",
                "intent": "question",
                "summary": "They ask who is calling.",
            }
        ],
    )
    payload = OllamaAdapter._reply_payload(context)
    assert "caller_meant" not in payload
    assert payload["earlier_turns"][0]["summary"] == "They ask who is calling."
    assert payload["application"]["speaks_after_you"] is True


async def test_unverified_lead_in_never_echoes_digits_or_asks_to_verify(tmp_path):
    llm = FakeLLMAdapter(
        [
            _turn("Thanks for confirming.", identity_confirmed=True),
            _turn("Got it, 4821. That opens your loan details.", verification_value="4821"),
            _turn("Your EMI of ₹4,250 was due on 5 December 2026."),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, this is Asha.")
    speech = _Speech()
    await agent.handle_text("Four eight two one.", on_response_chunk=speech)
    assert "4821" not in speech.text.replace(",", "")
    assert "loan" not in speech.text
    assert agent.state.phase == CallPhase.VERIFIED


async def test_closing_turn_ends_with_the_applications_line_without_saying_sorry_twice(
    tmp_path,
):
    agent, _ = await _verified(tmp_path, _turn("I'm sorry to hear that.", Intent.HARDSHIP))
    speech = _Speech()
    reply = await agent.handle_text("I lost my job last month.", on_response_chunk=speech)
    assert reply.closed and reply.outcome == CallOutcome.ESCALATED
    assert speech.text.count("sorry to hear") == 1
    assert "someone from our team will reach out" in speech.text
    assert speech.text.endswith("Goodbye.")
    assert "?" not in speech.text


async def test_lead_in_question_and_goodbye_are_not_spoken(tmp_path):
    agent, _ = await _verified(
        tmp_path,
        _turn("Ha, good question. Shall we talk about the payment? Goodbye.", Intent.QUESTION),
    )
    speech = _Speech()
    await agent.handle_text("Who won the match yesterday?", on_response_chunk=speech)
    assert speech.text.startswith("Ha, good question.")
    assert "Shall we" not in speech.text and "Goodbye" not in speech.text
    assert speech.text.endswith("When do you think you'll be able to make this payment?")


async def test_a_repeat_held_back_is_spoken_when_the_caller_asked_for_it(tmp_path):
    """Restating earlier words is held back, but it is the answer to "who is this again?"."""
    llm = FakeLLMAdapter(
        [
            _turn(
                "Thanks. I'm Priya from Lumen Finance, calling about an account matter.",
                identity_confirmed=True,
            ),
            _turn(
                "I'm Priya from Lumen Finance, calling about an account matter.", Intent.QUESTION
            ),
            # Written again once it is known that this is what the caller asked.
            _turn("I'm Priya from Lumen Finance, calling about an account matter."),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, this is Asha.")
    speech = _Speech()
    await agent.handle_text("Wait, who is calling?", on_response_chunk=speech)
    assert speech.text.startswith("I'm Priya from Lumen Finance")
    assert speech.text.endswith("Could you tell me those four digits?")


async def test_a_repeat_is_held_back_when_nothing_asked_for_it(tmp_path):
    agent, llm = await _verified(
        tmp_path,
        _turn("I can help you with your Lumen Finance account today."),
        _turn("I can help you with your Lumen Finance account today.", Intent.OTHER),
    )
    await agent.handle_text("Right.")
    speech = _Speech()
    await agent.handle_text("Hmm, okay then.", on_response_chunk=speech)
    assert "Lumen Finance" not in speech.text


class _SlowToUnderstand(FakeLLMAdapter):
    """The understand step of the turns in `slow` (1-based) waits on a gate."""

    def __init__(self, decisions, slow=()):
        super().__init__(decisions)
        self.gate = asyncio.Event()
        self.slow = set(slow)
        self.cancelled = False

    async def interpret(self, context):
        understood = await super().interpret(context)
        if self.interpret_calls in self.slow:
            try:
                await self.gate.wait()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
        return understood


async def _cut_off(agent, text: str, *, audio_started: bool) -> None:
    event = TranscriptEvent(
        call_id=agent.state.call_id, utterance_id=uuid4(), is_final=True, text=text
    )
    turn = asyncio.create_task(agent.handle_transcript(event, on_response_chunk=_Speech()))
    await asyncio.sleep(0.02)
    turn.cancel()
    await asyncio.gather(turn, return_exceptions=True)
    agent.interrupted(event.utterance_id, audio_started=audio_started)


def _barge_in_call() -> _SlowToUnderstand:
    return _SlowToUnderstand(
        [
            _turn("I'm Priya from Lumen Finance.", identity_confirmed=True),
            _turn("It is the one with Lumen Finance.", Intent.QUESTION),
            _turn("It keeps your details private.", Intent.QUESTION),
        ],
        slow={2},
    )


@pytest.mark.parametrize("finished", [True, False])
async def test_a_cut_off_turn_is_still_understood_before_the_next_reply(tmp_path, finished):
    llm = _barge_in_call()
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, who's this?")
    await _cut_off(agent, "Which account?", audio_started=True)
    assert not llm.cancelled  # it goes on in the background
    if finished:
        llm.gate.set()
        await asyncio.sleep(0.01)
    else:
        asyncio.get_running_loop().call_later(0.05, llm.gate.set)
    speech = _Speech()
    await agent.handle_text("And why do you need it?", on_response_chunk=speech)
    assert speech.text.startswith("Hmm,") is not finished  # heard only when there is a wait
    reply_context = next(c for c in reversed(llm.contexts) if c.lead_in)
    assert [turn["caller_said"] for turn in reply_context.earlier_turns] == [
        "Yes, who's this?",
        "Which account?",
    ]


async def test_waiting_for_a_cut_off_turn_has_a_limit(tmp_path, monkeypatch):
    monkeypatch.setattr("emi_agent.application.text_agent._CATCH_UP_SECONDS", 0.05)
    llm = _barge_in_call()
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, who's this?")
    await _cut_off(agent, "Which account?", audio_started=True)
    speech = _Speech()
    await agent.handle_text("And why do you need it?", on_response_chunk=speech)
    assert "It keeps your details private." in speech.text
    assert llm.cancelled


async def test_an_undone_turn_stops_its_understand_step(tmp_path):
    """Nothing was heard: the words join the next utterance and are understood with it."""
    llm = _barge_in_call()
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, who's this?")
    await _cut_off(agent, "Which", audio_started=False)
    await asyncio.sleep(0)
    assert llm.cancelled
    await agent.handle_text("account?")
    assert llm.interpret_contexts[-1].current_transcript == "Which account?"


async def test_lead_in_leaves_caller_dates_and_checking_to_the_application(tmp_path):
    agent, _ = await _verified(
        tmp_path,
        _turn(
            "Great. You said you'll pay on December 20. Let me check that.",
            Intent.PROMISE_TO_PAY,
        ),
    )
    speech = _Speech()
    await agent.handle_text("I'll pay on the 20th.", on_response_chunk=speech)
    assert speech.text.startswith("Great.")
    assert "You said" not in speech.text and "Let me check" not in speech.text
    assert speech.text.endswith("20 December 2026?")


async def test_unverified_lead_in_never_mentions_the_loan(tmp_path):
    llm = FakeLLMAdapter(
        [_turn("Hi. We've been trying to reach you about your loan.", identity_confirmed=True)]
    )
    agent = await _agent(llm, tmp_path)
    speech = _Speech()
    await agent.handle_text("Yes, what is it?", on_response_chunk=speech)
    assert "loan" not in speech.text
    assert speech.text.startswith("Hi.")


async def test_words_after_the_lead_in_started_are_a_new_turn(tmp_path):
    """Once the caller has heard the agent start, their next words are a turn of their own."""
    release = asyncio.Event()

    class _Slow(FakeLLMAdapter):
        async def interpret(self, context):
            await release.wait()
            return await super().interpret(context)

    llm = _Slow(
        [
            _turn("Sure.", identity_confirmed=True),
            _turn("Thanks, Asha.", identity_confirmed=True),
        ]
    )
    agent = await _agent(llm, tmp_path)
    agent._begin_turn("u1")
    turn = asyncio.create_task(agent._handle_caller_text("Yes it's me, but", _Speech()))
    for _ in range(20):
        await asyncio.sleep(0)
    turn.cancel()
    with pytest.raises(asyncio.CancelledError):
        await turn
    agent.interrupted("u1", audio_started=True)
    release.set()
    await agent.handle_text("who is calling?")
    assert llm.interpret_contexts[-1].current_transcript == "who is calling?"


async def test_a_sentence_said_twice_in_one_reply_is_spoken_once():
    from emi_agent.application.text_agent import _QuestionFilter

    speech = _Speech()
    reply = _QuestionFilter(speech, drop_questions=True)
    await reply.feed(
        "Aapki EMI ₹1,475 hai aur 6 December ko dene ki thi. "
        "Main bata rahi hoon ki aapki EMI ₹1,475 hai aur 6 December ko dene ki thi. "
        "Theek hai."
    )
    await reply.finish()
    assert speech.text.count("₹1,475") == 1
    assert "Theek hai." in speech.text


async def test_nothing_follows_a_condolence():
    from emi_agent.application.text_agent import _QuestionFilter

    speech = _Speech()
    reply = _QuestionFilter(speech)
    await reply.feed("I'm so sorry for your loss. I'm calling about an account matter.")
    await reply.finish()
    assert speech.text.strip() == "I'm so sorry for your loss."
    speech = _Speech()
    reply = _QuestionFilter(speech)
    await reply.feed("बहुत दुखद खबर, मेरी शुभकामनाएँ।")
    await reply.finish()
    assert speech.text == ""  # "best wishes": the application's condolence is used instead


@pytest.mark.parametrize(
    "reply",
    [
        "Sure. Aapne jo 4821 keh diya hai, main check kar rahi hoon.",
        "Sure. You gave me 4 8 2 1.",
        "Sure. You gave me four, eight, two, one.",
        "Sure. आपने ४८२१ बताया।",
    ],
)
async def test_the_verifier_is_never_echoed_even_after_verification(tmp_path, reply):
    agent, _ = await _verified(tmp_path, _turn(reply, Intent.OTHER))
    speech = _Speech()
    await agent.handle_text("Can we talk in Hindi please?", on_response_chunk=speech)
    assert speech.text.startswith("Sure. ")
    for digits in ("4821", "4 8 2 1", "eight", "४८२१"):
        assert digits not in speech.text


@pytest.mark.parametrize(
    "claim",
    [
        "I'll go ahead and process the payment right away. You won't need to do anything else.",
        "We'll make sure to update the account accordingly.",
        "You mentioned you'll pay, so I’ll send you a link.",
        "I can guide you through the process.",
        "However, our records show that you have an outstanding payment.",
        "कल तक तो पूरा कर दूंगा।",
        "बीमारी के समय भी आपको अपनी ज़िम्मेदारियों का ध्यान रखना होगा।",
        "बीमारी के समय भी आपको अपने भुगतान का ध्यान रखना होगा।",
        "You really have to plan for this.",
        "I'm just checking a few details for you.",
        "I've sent you a payment link. Please pay at your earliest convenience.",
        "We have already arranged everything for you.",
        "Your account has been updated.",
        "मैंने आपको link भेज दिया है।",
    ],
)
async def test_the_model_makes_no_commitment_and_no_lecture(tmp_path, claim):
    agent, _ = await _verified(tmp_path, _turn(f"Okay. {claim}", Intent.OTHER))
    speech = _Speech()
    await agent.handle_text("Hmm, alright.", on_response_chunk=speech)
    for sentence in claim.split(". "):
        assert sentence not in speech.text


@pytest.mark.parametrize(
    "reply",
    ["I've heard you, that sounds hard.", "I have your due date here.", "समझ गई, आपने बता दिया।"],
)
async def test_listening_is_not_a_claim_of_action(tmp_path, reply):
    agent, _ = await _verified(tmp_path, _turn(reply, Intent.OTHER))
    speech = _Speech()
    await agent.handle_text("Things are difficult.", on_response_chunk=speech)
    assert speech.text.startswith(reply)


async def test_an_offer_to_help_is_not_a_commitment(tmp_path):
    reply = "I'll be happy to help. We keep your account private."
    agent, _ = await _verified(tmp_path, _turn(reply, Intent.QUESTION))
    speech = _Speech()
    await agent.handle_text("Is this safe?", on_response_chunk=speech)
    assert speech.text.startswith(reply)


async def test_an_amount_with_paise_is_not_cut_at_the_decimal_point(tmp_path):
    """The stream can stop at "₹5,032." before the "50" arrives."""
    spoken = _Speech()
    sentences = _QuestionFilter(spoken, drop_pattern=re.compile("₹"))
    for chunk in ("Sure. You asked about ₹5,032.", "50 today. ", "That's fine."):
        await sentences.feed(chunk)
    await sentences.finish()
    assert spoken.text == "Sure. That's fine."


async def test_sympathy_is_spoken_when_the_lead_in_showed_none(tmp_path):
    agent, _ = await _verified(tmp_path, _turn("Thanks for telling me.", Intent.HARDSHIP))
    speech = _Speech()
    await agent.handle_text("I lost my job.", on_response_chunk=speech)
    assert "I'm sorry to hear that." in speech.text


async def test_sympathy_is_not_doubled(tmp_path):
    agent, _ = await _verified(
        tmp_path, _turn("I'm so sorry to hear about your job.", Intent.HARDSHIP)
    )
    speech = _Speech()
    await agent.handle_text("I lost my job.", on_response_chunk=speech)
    assert speech.text.count("sorry") == 1


@pytest.mark.parametrize(
    ("sentence", "spoken"),
    [
        ("That's not correct, Asha.", False),
        ("Yes, that is right.", False),
        ("It doesn't match.", False),
        ("आपकी जन्म तिथि सही है।", False),
        ("It's so I only discuss the correct account with you.", True),
        ("That's completely understandable.", True),
        ("Right, take your time.", True),
    ],
)
async def test_only_the_check_says_whether_the_verifier_is_right(sentence, spoken):
    speech = _Speech()
    sentences = _QuestionFilter(speech, drop_pattern=_VERIFYING_DROP)
    await sentences.feed(sentence)
    await sentences.finish()
    assert (sentence in speech.text) is spoken


async def test_the_same_question_about_the_check_is_answered_every_time(tmp_path):
    """ "Which account number?" got the same stock sentence five times on a live call."""
    answer = "The account number you have with Lumen Finance."
    llm = FakeLLMAdapter(
        [
            _turn("I'm Priya from Lumen Finance.", identity_confirmed=True),
            _turn(answer, Intent.QUESTION),
            _turn(answer, Intent.VERIFIER),  # the model labels some of these as "verifier"
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, who's this?")
    spoken = []
    for _ in range(2):
        speech = _Speech()
        await agent.handle_text("Which account number?", on_response_chunk=speech)
        assert speech.text.startswith(answer)
        spoken.append(speech.text)
    assert spoken[0] != spoken[1]  # the question after it is in other words
    assert agent.state.verification_attempts == 0


def test_verifying_prompt_says_which_account_and_whose_date_of_birth():
    assert "the account Asha Nair has with Lumen Finance" in verifying_reply_system(
        "Asha Nair", "last4"
    )
    assert "the date of birth of Ravi Kumar" in verifying_reply_system("Ravi Kumar", "dob")


async def test_digits_are_checked_whatever_the_turn_was_labelled(tmp_path):
    class _StickyLabel(FakeLLMAdapter):
        async def interpret(self, context):
            understood = await super().interpret(context)
            if understood.verifier_value is None:
                return understood
            return understood.model_copy(update={"intent": Intent.ALREADY_PAID})

    llm = _StickyLabel(
        [
            _turn("I'm Priya from Lumen Finance.", identity_confirmed=True),
            _turn("Thank you.", verification_value="4821"),
            _turn("Your EMI of ₹4,250 was due on 5 December 2026."),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes.")
    await agent.handle_text("Sorry. Yeah. It's four eight two one.")
    assert agent.state.phase == CallPhase.VERIFIED


@pytest.mark.parametrize(
    ("said", "verified"),
    [("Sorry. Yeah. It's four eight two one.", True), ("I paid 4250 yesterday.", False)],
)
async def test_right_digits_count_even_if_the_model_missed_them(tmp_path, said, verified):
    llm = FakeLLMAdapter(
        [
            _turn("I'm Priya from Lumen Finance.", identity_confirmed=True),
            _turn("Thank you.", Intent.ALREADY_PAID),
            _turn("Your EMI of ₹4,250 was due on 5 December 2026."),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes.")
    await agent.handle_text(said)
    assert (agent.state.phase == CallPhase.VERIFIED) is verified
    assert agent.state.verification_attempts == int(verified)
