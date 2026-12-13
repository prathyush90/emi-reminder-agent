"""Barge-in: cut-off replies stay in history, backchannel never interrupts the agent."""

import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from starlette.testclient import TestClient

from emi_agent import webapp
from emi_agent.adapters.fakes import (
    FakeBorrowerRepository,
    FakeCallRepository,
    FakeLLMAdapter,
    FakePaymentLinkTool,
)
from emi_agent.application.policy import is_backchannel, is_barge_in_speech
from emi_agent.application.session import open_call_session
from emi_agent.application.text_agent import (
    INTERRUPTED_MARKER,
    NOT_HEARD_MARKER,
    TextCallAgent,
)
from emi_agent.domain import BorrowerRecord, CallPhase, Decision, TranscriptEvent
from emi_agent.persistence.outbox import JsonlOutbox

ROOT = Path(__file__).resolve().parents[1]
BORROWERS = [
    BorrowerRecord.model_validate(row)
    for row in json.loads((ROOT / "data" / "borrowers.json").read_text(encoding="utf-8"))
]
ASK = "Thanks for confirming. I'm Priya from Lumen Finance. Could you tell me the last four digits?"
# What the caller hears: the model's acknowledgement, then the application's own question.
SPOKEN_ASK = (
    "Thanks for confirming. I'm Priya from Lumen Finance. "
    "Could you tell me the last four digits of your Lumen Finance account number?"
)


def _confirm() -> Decision:
    return Decision(
        response_text=ASK,
        identity_confirmed=True,
    )


class _GatedLLM(FakeLLMAdapter):
    """Streams the first sentence, then waits on a gate so the test can cancel mid-reply."""

    def __init__(self, decisions, *, stream_first: bool = True):
        super().__init__(decisions)
        self.gate = asyncio.Event()
        self.stream_first = stream_first

    async def decide_streaming(self, context, on_response_chunk):
        decision = await self.decide(context)
        if self.stream_first:
            await on_response_chunk("Thanks for confirming. ")
        await self.gate.wait()
        await on_response_chunk(decision.response_text)
        return decision


async def _agent(llm, tmp_path) -> TextCallAgent:
    repo = FakeCallRepository()
    session = await open_call_session(
        FakeBorrowerRepository(BORROWERS),
        repo,
        borrower_id=BORROWERS[0].borrower_id,
        call_id=uuid4(),
        started_at=datetime(2026, 12, 12, 10, tzinfo=UTC),
        language=BORROWERS[0].preferred_language,
        provider="fake",
        model="fake",
        prompt_version="test",
    )
    agent = TextCallAgent(
        session, llm, FakePaymentLinkTool(), repo, JsonlOutbox(tmp_path / "outbox.jsonl")
    )
    await agent.start()
    return agent


def _final(agent: TextCallAgent, text: str) -> TranscriptEvent:
    return TranscriptEvent(
        call_id=agent.state.call_id, utterance_id=uuid4(), is_final=True, text=text
    )


async def _sink(_chunk: str) -> None:
    return None


async def _cancel_mid_reply(agent, event, *, audio_started: bool) -> None:
    task = asyncio.create_task(agent.handle_transcript(event, on_response_chunk=_sink))
    await asyncio.sleep(0.01)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    agent.interrupted(event.utterance_id, audio_started=audio_started)


async def test_unheard_undecided_reply_merges_caller_words_into_next_turn(tmp_path):
    llm = _GatedLLM([_confirm(), _confirm()], stream_first=False)
    agent = await _agent(llm, tmp_path)
    await _cancel_mid_reply(agent, _final(agent, "Yeah. Sure."), audio_started=False)

    assert agent.state.phase == CallPhase.OPENING
    assert [t.role for t in agent.state.recent_turns] == ["agent"]

    llm.gate.set()
    await agent.handle_transcript(_final(agent, "This is Asha."), on_response_chunk=_sink)
    assert llm.contexts[-1].current_transcript == "Yeah. Sure. This is Asha."
    borrower_turns = [t.text for t in agent.state.recent_turns if t.role == "borrower"]
    assert borrower_turns == ["Yeah. Sure. This is Asha."]


async def test_partially_heard_reply_is_kept_as_interrupted(tmp_path):
    llm = _GatedLLM([_confirm(), _confirm()])
    agent = await _agent(llm, tmp_path)
    await _cancel_mid_reply(agent, _final(agent, "Yes. You are."), audio_started=True)

    last = agent.state.recent_turns[-1]
    assert last.role == "agent"
    assert last.text == "Thanks for confirming." + INTERRUPTED_MARKER

    llm.gate.set()
    await agent.handle_transcript(_final(agent, "Who is this?"), on_response_chunk=_sink)
    history = [(t.role, t.text) for t in llm.contexts[-1].recent_turns]
    assert ("agent", "Thanks for confirming." + INTERRUPTED_MARKER) in history


async def test_finished_reply_cut_during_playback_is_marked(tmp_path):
    llm = FakeLLMAdapter([_confirm()])
    agent = await _agent(llm, tmp_path)
    event = _final(agent, "Yes.")
    await agent.handle_transcript(event, on_response_chunk=_sink)
    assert agent.state.phase == CallPhase.VERIFYING

    agent.interrupted(event.utterance_id, audio_started=True)
    assert agent.state.recent_turns[-1].text == SPOKEN_ASK + INTERRUPTED_MARKER
    assert agent.state.phase == CallPhase.VERIFYING  # applied state is kept

    agent.interrupted(event.utterance_id, audio_started=True)  # idempotent
    assert agent.state.recent_turns[-1].text == SPOKEN_ASK + INTERRUPTED_MARKER


async def test_reply_finished_but_never_played_is_marked_not_heard(tmp_path):
    agent = await _agent(FakeLLMAdapter([_confirm()]), tmp_path)
    event = _final(agent, "Yes.")
    await agent.handle_transcript(event, on_response_chunk=_sink)
    agent.interrupted(event.utterance_id, audio_started=False)
    assert agent.state.recent_turns[-1].text == SPOKEN_ASK + NOT_HEARD_MARKER


async def test_stale_interruption_for_an_older_turn_is_ignored(tmp_path):
    agent = await _agent(FakeLLMAdapter([_confirm(), _confirm()]), tmp_path)
    first = _final(agent, "Yes.")
    await agent.handle_transcript(first, on_response_chunk=_sink)
    await agent.handle_transcript(_final(agent, "Okay."), on_response_chunk=_sink)
    before = [t.text for t in agent.state.recent_turns]
    agent.interrupted(first.utterance_id, audio_started=True)
    assert [t.text for t in agent.state.recent_turns] == before


@pytest.mark.parametrize(
    ("text", "backchannel", "barge"),
    [
        ("Yeah.", True, False),
        ("ok okay", True, False),
        ("Hmm", True, False),
        ("हाँ जी.", True, False),
        ("ठीक है", True, False),
        ("no", False, True),
        ("stop", False, True),
        ("नहीं", False, True),
        ("Yes, it's four eight two one", False, True),
        ("", False, False),
    ],
)
def test_backchannel_classification(text, backchannel, barge):
    assert is_backchannel(text) is backchannel
    assert is_barge_in_speech(text) is barge


# --- end-to-end through the websocket supervisor ----------------------------------------


class _ScriptedSTT:
    """Emits caller speech at points in the call the test waits for."""

    def __init__(self, script):
        self.script = script

    def stream_transcripts(self, audio_chunks, *, call_id, utterance_id, language=None):
        async def events():
            turn = None
            for wait_for, kind, text in self.script:
                await _until(wait_for)
                if kind == "start" or turn is None:
                    turn = uuid4()
                yield TranscriptEvent(
                    call_id=call_id,
                    utterance_id=turn,
                    is_final=kind == "final",
                    text=text,
                    speech_started=kind == "start",
                    provider_event_type={
                        "start": "StartOfTurn",
                        "update": "Update",
                        "final": "EndOfTurn",
                    }[kind],
                )
            async for _ in audio_chunks:  # like a live stream: runs until the client stops
                pass

        return events()


class _SlowTTS:
    """Sends audio immediately but keeps the stream open, like a reply still playing."""

    reply_audio_sent = False

    def stream_audio(self, text, *, language):
        async def audio():
            yield text.encode()

        return audio()

    def stream_audio_chunks(self, text_chunks, *, language):
        async def audio():
            async for text in text_chunks:
                if text:
                    _SlowTTS.reply_audio_sent = True
                    yield text.encode()

        return audio()


async def _until(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError("scripted condition not reached")
        await asyncio.sleep(0.01)


LLM: FakeLLMAdapter


def test_websocket_backchannel_ignored_then_real_words_interrupt(monkeypatch, tmp_path):
    global LLM
    LLM = FakeLLMAdapter(
        [
            _confirm(),
            Decision(response_text="I'm Priya from Lumen Finance."),
        ]
    )
    _SlowTTS.reply_audio_sent = False
    script = [
        (lambda: True, "start", ""),
        (lambda: True, "final", "Yes, this is Asha."),
        (lambda: _SlowTTS.reply_audio_sent, "start", ""),
        (lambda: True, "update", "yeah"),
        (lambda: True, "final", "Yeah."),  # agent still playing: backchannel, ignored
        (lambda: True, "start", ""),
        (lambda: True, "update", "wait who"),  # real words: barge-in
        (lambda: True, "final", "Wait, who is this?"),
    ]
    monkeypatch.setenv("STT_PROVIDER", "fake")
    monkeypatch.setenv("TTS_PROVIDER", "fake")
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("OUTBOX_PATH", str(tmp_path / "outbox.jsonl"))
    monkeypatch.setattr(webapp, "create_stt_adapter", lambda settings: _ScriptedSTT(script))
    monkeypatch.setattr(webapp, "create_tts_adapter", lambda settings: _SlowTTS())
    monkeypatch.setattr(webapp, "OllamaAdapter", lambda **kwargs: LLM)

    events: list[dict] = []
    with TestClient(webapp.app).websocket_connect("/ws/voice") as socket:
        socket.send_json({"type": "start", "borrower_id": BORROWERS[0].borrower_id})
        while True:
            message = socket.receive()
            if message.get("type") == "websocket.close":
                break
            if message.get("text"):
                payload = json.loads(message["text"])
                events.append(payload)
                if payload["type"] == "assistant_text_done" and len(LLM.interpret_contexts) >= 2:
                    socket.send_json({"type": "stop"})
                    break

    types = [e["type"] for e in events]
    assert "backchannel_ignored" in types
    ignored_at = types.index("backchannel_ignored")
    assert "barge_in" in types[ignored_at:]  # the later "wait who" interrupts the reply
    assert len(LLM.interpret_contexts) == 2  # "Yeah." never became a turn
    second = LLM.interpret_contexts[1]
    assert second.current_transcript == "Wait, who is this?"
    agent_turns = [t.text for t in second.recent_turns if t.role == "agent"]
    assert agent_turns[-1] == SPOKEN_ASK + INTERRUPTED_MARKER


async def test_verbatim_repeat_is_caught_before_speech_and_regenerated(tmp_path):
    llm = FakeLLMAdapter(
        [
            _confirm(),
            _confirm(),  # the model starts to repeat its previous reply word for word
            Decision(
                response_text="Sure. Could you share the last four digits of your account number?",
            ),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes.")
    chunks: list[str] = []

    async def sink(chunk: str) -> None:
        chunks.append(chunk)

    reply = await agent.handle_text("Ok.", on_response_chunk=sink)
    spoken = "".join(chunks)
    assert "Priya" not in spoken  # the repeated opening never reached the voice
    assert reply.response_text.startswith("Sure.")
    assert llm.contexts[-1].avoid_repeating == SPOKEN_ASK


def test_each_answered_turn_reports_one_latency_row(monkeypatch, tmp_path):
    global LLM
    LLM = FakeLLMAdapter([_confirm(), Decision(response_text="I'm Priya from Lumen Finance.")])
    script = [(lambda: True, "start", ""), (lambda: True, "final", "Yes, this is Asha.")]
    monkeypatch.setenv("STT_PROVIDER", "fake")
    monkeypatch.setenv("TTS_PROVIDER", "fake")
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("OUTBOX_PATH", str(tmp_path / "outbox.jsonl"))
    monkeypatch.setattr(webapp, "create_stt_adapter", lambda settings: _ScriptedSTT(script))
    monkeypatch.setattr(webapp, "create_tts_adapter", lambda settings: _SlowTTS())
    monkeypatch.setattr(webapp, "OllamaAdapter", lambda **kwargs: LLM)

    rows: list[dict] = []
    with TestClient(webapp.app).websocket_connect("/ws/voice") as socket:
        socket.send_json({"type": "start", "borrower_id": BORROWERS[0].borrower_id})
        while not rows:
            message = socket.receive()
            if message.get("type") == "websocket.close":
                break
            if message.get("text"):
                payload = json.loads(message["text"])
                assert payload["type"] != "timing"  # the old per-component timings are gone
                if payload["type"] == "turn_latency":
                    rows.append(payload)
        socket.send_json({"type": "stop"})

    assert rows[0]["turn"] == 1
    assert rows[0]["tts_ms"] >= 0
    assert rows[0]["llm_first_token_ms"] is None  # the fake model has no token clock
    # The scripted STT gives no audio window, so STT and first-word times are unknown, not guessed.
    assert rows[0]["stt_ms"] is None and rows[0]["first_word_ms"] is None


@pytest.mark.parametrize("ending", [None, ("final", "")])
def test_call_does_not_hang_when_an_interruption_leads_to_no_words(monkeypatch, tmp_path, ending):
    """The greeting was cut off but no sentence followed: the silence prompt must still come."""
    global LLM
    LLM = FakeLLMAdapter([])
    audio_started = [False]

    class _TTS(_SlowTTS):
        def stream_audio(self, text, *, language):
            async def audio():
                audio_started[0] = True
                yield text.encode()

            return audio()

    script = [
        (lambda: audio_started[0], "start", ""),
        (lambda: True, "update", "two"),
    ]
    if ending:
        script.append((lambda: True, *ending))
    monkeypatch.setenv("STT_PROVIDER", "fake")
    monkeypatch.setenv("TTS_PROVIDER", "fake")
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("OUTBOX_PATH", str(tmp_path / "outbox.jsonl"))
    monkeypatch.setenv("SILENCE_FIRST_NUDGE_AFTER_MS", "300")
    monkeypatch.setattr(webapp, "create_stt_adapter", lambda settings: _ScriptedSTT(script))
    monkeypatch.setattr(webapp, "create_tts_adapter", lambda settings: _TTS())
    monkeypatch.setattr(webapp, "OllamaAdapter", lambda **kwargs: LLM)

    types: list[str] = []
    with TestClient(webapp.app).websocket_connect("/ws/voice") as socket:
        socket.send_json({"type": "start", "borrower_id": BORROWERS[0].borrower_id})
        deadline = time.monotonic() + 5
        while "silence_nudge" not in types and time.monotonic() < deadline:
            message = socket.receive()
            if message.get("text"):
                types.append(json.loads(message["text"])["type"])
        socket.send_json({"type": "stop"})

    assert "barge_in" in types
    assert types.index("silence_nudge") > types.index("barge_in")


@pytest.mark.parametrize(
    ("said", "model_read", "passes", "attempts"),
    [
        ("Sure. Sure. It's four eight two one. Sorry.", "4281", True, 1),  # the model swapped two
        ("It's four two eight one.", "4821", False, 1),  # wrong digits never become right ones
        ("Not 3657, it's four eight two one.", "4821", True, 1),  # several groups: model chooses
        ("four eight two", "482", False, 0),
        ("It's four eight", "4821", False, 0),  # the model made up the other two
    ],
)
async def test_account_digits_come_from_the_callers_words(
    tmp_path, said, model_read, passes, attempts
):
    llm = FakeLLMAdapter(
        [
            _confirm(),
            Decision(response_text="Thanks.", verification_value=model_read),
            Decision(response_text="Thanks."),
        ]
    )
    agent = await _agent(llm, tmp_path)
    await agent.handle_text("Yes.")
    await agent.handle_text(said)
    assert (agent.state.phase == CallPhase.VERIFIED) is passes
    assert agent.state.verification_attempts == attempts  # half a number is not an attempt
