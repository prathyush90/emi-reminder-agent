"""Parallel turns: the reply (a lead-in) starts while the caller's words are being understood.

The lead-in uses the previous turn's understanding; the application routes on this turn's and
always speaks its own line after the lead-in.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime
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
from emi_agent.adapters.ollama_prompts import (
    opening_reply_system,
    verified_reply_system,
    verifying_reply_system,
)
from emi_agent.application.session import open_call_session
from emi_agent.application.text_agent import TextCallAgent
from emi_agent.domain import (
    AgentContext,
    BorrowerRecord,
    CallOutcome,
    CallPhase,
    Decision,
    FactSource,
    FactValue,
    Intent,
    TranscriptEvent,
    Turn,
)
from emi_agent.persistence.outbox import JsonlOutbox

ROOT = Path(__file__).resolve().parents[1]
BORROWERS = [
    BorrowerRecord.model_validate(row)
    for row in json.loads((ROOT / "data" / "borrowers.json").read_text(encoding="utf-8"))
]
ASHA = BORROWERS[0]  # last4 4821
NOW = datetime(2026, 12, 12, 10, tzinfo=UTC)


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
    reply_context = llm.contexts[-1]
    assert [turn["caller_said"] for turn in reply_context.earlier_turns] == [
        "Yes, who's this?",
        "Which account?",
    ]


@pytest.mark.parametrize("audio_started", [True, False])
async def test_words_cut_off_during_the_wait_join_the_next_turn(tmp_path, audio_started):
    """Two quick interruptions: the second lands while the first turn is still being read."""
    llm = _barge_in_call()
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes, who's this?")
    await _cut_off(agent, "Which account?", audio_started=True)
    await _cut_off(agent, "And why do you need it?", audio_started=audio_started)
    assert not llm.cancelled  # the first turn is still being understood
    llm.gate.set()
    await agent.handle_text("Hello?")
    assert llm.interpret_contexts[-1].current_transcript == "And why do you need it? Hello?"
    assert [turn["caller_said"] for turn in llm.contexts[-1].earlier_turns] == [
        "Yes, who's this?",
        "Which account?",
    ]
    await agent.handle_text("Are you there?")  # carried over once only
    last = llm.interpret_contexts[-1]
    assert last.current_transcript == "Are you there?"
    said = [turn.text for turn in last.recent_turns if turn.role == "borrower"]
    assert said == ["Yes, who's this?", "Which account?", "And why do you need it? Hello?"]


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


@pytest.mark.parametrize(
    "reply",
    [
        "You said you paid last week, and I hear you.",
        "I'm calling about an account matter. I'm Priya from Lumen Finance.",
        "It was due on 5 December, and our team can look at that.",
        "ठीक है, 20 दिसंबर आपके लिए सही है।",
    ],
)
async def test_the_reply_is_spoken_as_the_model_wrote_it(tmp_path, reply):
    """What a reply may say is in its prompt: nothing cuts its sentences out afterwards."""
    agent, _ = await _verified(tmp_path, _turn(reply, Intent.OTHER))
    speech = _Speech()
    await agent.handle_text("I already told you.", on_response_chunk=speech)
    assert speech.text.startswith(reply)


class _Requests(OllamaAdapter):
    def __init__(self):
        super().__init__(base_url="http://unused", model="unused")
        self.sent = []

    async def _request(self, payload, schema, *, system_prompt, **_):
        self.sent.append(f"{system_prompt}\n{json.dumps(payload, ensure_ascii=False)}")
        return json.dumps({"response_text": "Okay."}), {}


@pytest.mark.parametrize("phase", [CallPhase.OPENING, CallPhase.VERIFYING, CallPhase.INTENT])
async def test_the_reply_model_gets_the_rules_state_history_and_summary(phase):
    """One prompt for each step of the call. Before verification the account facts are not in
    it, so there is nothing for the model to give away."""
    verified = phase == CallPhase.INTENT
    facts = {
        key: FactValue(value=value, source=FactSource.BORROWER_RECORD, observed_at=NOW)
        for key, value in {
            "emi_amount_spoken": "₹4,250",
            "due_date_spoken": "5 December 2026",
        }.items()
    }
    heard = Turn(
        role="agent", text="Hello there.", language=ASHA.preferred_language, occurred_at=NOW
    )
    llm = _Requests()
    await llm.decide(
        AgentContext(
            call_id=uuid4(),
            phase=phase,
            verified=verified,
            language=ASHA.preferred_language,
            contact_name="Asha Nair",
            verification_method="last4",
            current_transcript="What was that?",
            recent_turns=[heard],
            earlier_turns=[{"caller_said": "Hm.", "intent": "other", "summary": "Unsure."}],
            summary_so_far="They asked who is calling.",
            safe_facts=facts if verified else {},
            call_now=["No payment link has been sent."],
        )
    )
    sent = llm.sent[0]
    for part in ("Hello there.", "Unsure.", "They asked who is calling.", "What was that?"):
        assert part in sent
    assert ("₹4,250" in sent) is verified
    assert ("No payment link has been sent." in sent) is verified


def test_each_prompt_names_the_caller():
    assert "Asha Nair" in opening_reply_system("Asha Nair")
    assert "was due on 5 December" in verified_reply_system(
        "Asha Nair", "₹4,250", "5 December", True, [], "Sunday 13 December 2026"
    )


async def test_digits_the_caller_takes_back_are_not_checked(tmp_path):
    llm = FakeLLMAdapter(
        [
            _turn("Thank you.", identity_confirmed=True),
            _turn("That's fine.", Intent.DECLINE),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes.")
    await agent.handle_text("It's 4821... no wait, scratch that, I won't give it.")
    assert agent.state.phase == CallPhase.VERIFYING
    assert agent.state.verification_attempts == 0


async def test_an_unclear_answer_is_asked_again_by_the_reply_and_not_booked(tmp_path):
    """The reply model asks for the yes again, in its own words; the application adds nothing."""
    asked = "Sorry, I didn't catch that. Is the 20th all right for you?"
    agent, llm = await _verified(
        tmp_path,
        _turn("Sure.", Intent.PROMISE_TO_PAY, promise_date=date(2026, 12, 20)),
        _turn(asked, Intent.OTHER),
    )
    await agent.handle_text("I'll pay on 20 December.", on_response_chunk=_Speech())
    speech = _Speech()
    reply = await agent.handle_text("The twins in there is so.", on_response_chunk=speech)
    assert speech.text == reply.response_text == asked
    assert llm.contexts[-1].to_confirm == "they will pay on 20 December 2026"
    assert agent.state.promise_date is None
    done = await agent.handle_text("Yes.", on_response_chunk=_Speech())
    assert done.outcome == CallOutcome.PROMISE_TO_PAY


async def test_garbled_words_are_not_a_yes():
    """ "I set them to PPM already" booked a callback."""
    answers = [
        {
            "answer": "yes",
            "summary": "x",
            "intent": "callback_requested",
            "verifier_value": None,
            "promise_date": None,
            "callback_at": "2026-12-28T14:30:00+05:30",
        },
        {"caller_means": "nothing", "answer": "neither", "also_asks": False, "garbled": True},
    ]

    class _Scripted(OllamaAdapter):
        async def _request(self, payload, schema, **_):
            return json.dumps(answers.pop(0)), {}

    read = await _Scripted(base_url="http://test", model="m").interpret(
        AgentContext(
            call_id=uuid4(),
            phase=CallPhase.INTENT,
            verified=True,
            language=ASHA.preferred_language,
            current_transcript="I set them to PPM already.",
            awaiting_answer=True,
            awaiting_topic=Intent.CALLBACK_REQUESTED,
        )
    )
    assert (read.answer, read.intent, read.callback_at) == ("neither", Intent.OTHER, None)


@pytest.mark.parametrize(
    ("line", "only_goodbye", "intent"),
    [
        ("Okay, thank you. Bye.", True, Intent.OTHER),
        ("I paid it already, bye.", False, Intent.ALREADY_PAID),
    ],
)
async def test_a_plain_goodbye_is_not_acted_on_as_a_request(line, only_goodbye, intent):
    """ "Okay, thank you. Bye." was recorded as already paid."""
    answers = [
        {
            "summary": "x",
            "intent": "already_paid",
            "verifier_value": None,
            "promise_date": None,
            "callback_at": None,
            "says_goodbye": True,
        },
        {"besides_goodbye": "x", "only_goodbye": only_goodbye},
    ]

    class _Scripted(OllamaAdapter):
        async def _request(self, payload, schema, **_):
            return json.dumps(answers.pop(0)), {}

    read = await _Scripted(base_url="http://test", model="m").interpret(
        AgentContext(
            call_id=uuid4(),
            phase=CallPhase.INTENT,
            verified=True,
            language=ASHA.preferred_language,
            current_transcript=line,
        )
    )
    assert read.intent == intent
    assert read.says_goodbye
