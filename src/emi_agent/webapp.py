"""Local browser voice demo. Do not expose outside a trusted demo session."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID, uuid4

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .adapters.factory import create_stt_adapter, create_tts_adapter
from .adapters.fakes import (
    FakeBorrowerRepository,
    FakeCallRepository,
    FakeHandoffAdapter,
    FakePaymentLinkTool,
)
from .adapters.ollama import OllamaAdapter
from .application.formatters import speech_text
from .application.policy import is_backchannel, is_barge_in_speech
from .application.session import open_call_session
from .application.silence import SilenceWatchdog
from .application.speech_clock import SpeechClock
from .application.text_agent import TextCallAgent
from .config import Settings
from .domain import BorrowerRecord, TurnMetric
from .persistence.outbox import JsonlOutbox

# Set per caller turn by reply_to; speaker tasks spawned inside inherit the same flag object,
# so the turn learns whether any of its audio reached the browser before a barge-in.
_ABBREVIATION_END = re.compile(r"(?:^|\s)(?:Rs|Dr|Mr|Mrs|Ms|No|St)\.$", re.I)
_REPLY_AUDIO_STARTED: ContextVar[list[bool] | None] = ContextVar(
    "reply_audio_started", default=None
)

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
app = FastAPI(title="YAL EMI Voice Demo")
app.mount("/static", StaticFiles(directory=WEB), name="static")
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
app.state.database = None
app.state.handoff_adapter = FakeHandoffAdapter()


class HandoffAction(BaseModel):
    agent_id: str = Field(min_length=1, max_length=120)


@app.on_event("startup")
async def initialize_handoff_storage() -> None:
    settings = Settings()
    if settings.llm_provider == "ollama":
        warm = OllamaAdapter(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            keep_alive=settings.ollama_keep_alive,
        )
        app.state.llm_warm_up = asyncio.create_task(warm.warm_up())
    if settings.database_url is not None and settings.database_url.get_secret_value().strip():
        from .persistence.database import Database
        from .persistence.handoff import SqlHandoffAdapter

        app.state.database = Database.from_settings(settings)
        app.state.handoff_adapter = SqlHandoffAdapter(app.state.database.sessions)


@app.on_event("shutdown")
async def close_handoff_storage() -> None:
    if app.state.database is not None:
        await app.state.database.close()


@app.get("/api/handoffs")
async def list_handoffs() -> list[dict[str, object]]:
    return await app.state.handoff_adapter.list_open()


@app.post("/api/handoffs/{handoff_id}/accept")
async def accept_handoff(handoff_id: UUID, action: HandoffAction) -> dict[str, str | None]:
    try:
        result = await app.state.handoff_adapter.accept(handoff_id, agent_id=action.agent_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Handoff not found") from exc
    return {
        "handoff_id": str(result.handoff_id),
        "status": result.status.value,
        "accepted_by": result.accepted_by,
    }


@app.post("/api/handoffs/{handoff_id}/complete")
async def complete_handoff(handoff_id: UUID, action: HandoffAction) -> dict[str, str | None]:
    try:
        result = await app.state.handoff_adapter.complete(handoff_id, agent_id=action.agent_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Handoff not found") from exc
    return {
        "handoff_id": str(result.handoff_id),
        "status": result.status.value,
        "accepted_by": result.accepted_by,
    }


@app.post("/api/handoffs/{handoff_id}/cancel")
async def cancel_handoff(handoff_id: UUID) -> dict[str, str | None]:
    try:
        result = await app.state.handoff_adapter.cancel(handoff_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Handoff not found") from exc
    return {
        "handoff_id": str(result.handoff_id),
        "status": result.status.value,
        "accepted_by": result.accepted_by,
    }


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.get("/handoff")
async def handoff_console() -> FileResponse:
    return FileResponse(WEB / "handoff.html")


def _borrowers() -> list[BorrowerRecord]:
    path = ROOT / "data" / "borrowers.json"
    return [BorrowerRecord.model_validate(item) for item in json.loads(path.read_text())]


@app.websocket("/ws/voice")
async def voice_socket(socket: WebSocket) -> None:
    await socket.accept()
    settings = Settings()
    send_lock = asyncio.Lock()
    background: set[asyncio.Task] = set()
    active_response: asyncio.Task | None = None
    playback_acks: dict[str, asyncio.Event] = {}
    # Set once the agent has closed the call and its goodbye has played: microphone input
    # stops, which ends the Deepgram STT stream (CloseStream), and the socket is closed.
    call_over = asyncio.Event()
    # Agent reply audio currently playing in the browser (first chunk sent, no ack/cancel yet).
    # Silence-nudge audio is excluded: "yeah" answering "are you still there?" is a reply.
    playing_ids: set[str] = set()

    def start_playing(playback_id: str, *, nudge: bool = False) -> None:
        if not nudge:
            playing_ids.add(playback_id)
        flag = _REPLY_AUDIO_STARTED.get()
        if flag is not None:
            flag[0] = True

    def end_playback(playback_id: str) -> None:
        playback_acks.pop(playback_id, None)
        playing_ids.discard(playback_id)

    started = time.perf_counter()
    call_id = uuid4()
    watchdog = SilenceWatchdog(
        first_nudge_after_ms=settings.silence_first_nudge_after_ms,
        repeat_nudge_after_ms=settings.silence_repeat_nudge_after_ms,
        max_nudges=settings.silence_max_nudges,
    )

    async def emit(payload: dict[str, object]) -> None:
        async with send_lock:
            await socket.send_json(payload)

    async def emit_audio(playback_id: str, data: bytes) -> None:
        async with send_lock:
            await socket.send_bytes(UUID(playback_id).bytes + data)

    async def next_message() -> dict | None:
        """The next browser message, or None once the call is over."""
        if call_over.is_set():
            return None
        receive = asyncio.ensure_future(socket.receive())
        ended = asyncio.ensure_future(call_over.wait())
        await asyncio.wait({receive, ended}, return_when=asyncio.FIRST_COMPLETED)
        ended.cancel()
        if receive.done():
            return receive.result()
        receive.cancel()
        return None

    # STT latency is the audio received by the time a final arrives, minus where the caller
    # last made a sound (measured from the audio; Flux does not report it).
    speech_clock = SpeechClock()
    turn_stt_ms: dict[UUID, float] = {}
    turn_count = [0]

    async def save_turn_latency(turn: int, latency: dict[str, float | None]) -> None:
        from .persistence.repositories import SqlEventRepository

        try:
            await SqlEventRepository(app.state.database.sessions).save_turn_metrics(
                [
                    TurnMetric(
                        call_id=call_id,
                        turn_index=turn,
                        stt_ms=latency["stt_ms"],
                        llm_ttft_ms=latency["llm_first_token_ms"],
                        llm_request_ttft_ms=latency["llm_request_ttft_ms"],
                        tts_first_audio_ms=latency["tts_ms"],
                        end_to_end_ms=latency["first_word_ms"],
                    )
                ]
            )
        except Exception:
            logger.warning("turn_latency_not_saved call_id=%s turn=%s", call_id, turn)

    async def audio_source():
        while True:
            message = await next_message()
            if message is None or message.get("type") == "websocket.disconnect":
                return
            data = message.get("bytes")
            if data:
                if len(data) != 640:
                    await emit(
                        {"type": "error", "message": "Expected 20 ms mono PCM16 frames at 16 kHz."}
                    )
                    continue
                speech_clock.add(data)
                yield data
                continue
            if not message.get("text"):
                continue
            control = json.loads(message["text"])
            if control.get("type") == "stop":
                return
            if control.get("type") == "playback_finished":
                ack = playback_acks.get(str(control.get("playback_id", "")))
                if ack is not None:
                    ack.set()
            elif control.get("type") == "barge_in" and agent.final_outcome is None:
                watchdog.disarm()
                if active_response and not active_response.done():
                    active_response.cancel()
                await emit({"type": "playback_cancelled"})

    def spawn(coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        background.add(task)

        def done(completed: asyncio.Task) -> None:
            background.discard(completed)
            if not completed.cancelled():
                error = completed.exception()
                if error is not None:
                    logger.error(
                        "Voice background task failed task=%s error=%s",
                        completed.get_name(),
                        error,
                        exc_info=(type(error), error, error.__traceback__),
                    )

        task.add_done_callback(done)
        return task

    try:
        first = await socket.receive_json()
        if first.get("type") != "start":
            await emit({"type": "error", "message": "Send start with a demo borrower first."})
            await socket.close(code=1008)
            return
        borrower_id = str(first.get("borrower_id", ""))
        borrowers = _borrowers()
        if app.state.database is not None:
            from .persistence.repositories import SqlBorrowerRepository, SqlCallRepository

            borrower_repo = SqlBorrowerRepository(app.state.database.sessions)
            call_repo = SqlCallRepository(app.state.database.sessions)
        else:
            borrower_repo = FakeBorrowerRepository(borrowers)
            call_repo = FakeCallRepository()
        session = await open_call_session(
            borrower_repo,
            call_repo,
            borrower_id=borrower_id,
            call_id=call_id,
            started_at=datetime.now(UTC),
            provider=settings.stt_provider,
            model=settings.deepgram_flux_stt_model,
        )
        stt = create_stt_adapter(settings)
        tts = create_tts_adapter(settings)
        llm = OllamaAdapter(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.llm_timeout_seconds,
            keep_alive=settings.ollama_keep_alive,
        )
        # Loads the model while the greeting plays, if it is not loaded already.
        warm_up = getattr(llm, "warm_up", None)
        if warm_up is not None:
            spawn(warm_up())
        outbox_path = ROOT.parent / settings.outbox_path
        agent = TextCallAgent(
            session,
            llm,
            FakePaymentLinkTool(delay_seconds=settings.mock_payment_link_delay_seconds),
            call_repo,
            JsonlOutbox(outbox_path),
            handoff_adapter=app.state.handoff_adapter,
            verifier_grace_seconds=settings.verifier_grace_seconds,
        )
        await emit(
            {
                "type": "ready",
                "call_id": str(call_id),
                "language": session.state.language.value,
                "stt_provider": settings.stt_provider,
                "tts_provider": settings.tts_provider,
                "sample_rate_in": settings.deepgram_stt_sample_rate,
                "sample_rate_out": getattr(tts, "sample_rate", settings.deepgram_tts_sample_rate),
            }
        )

        async def speak(
            text: str,
            *,
            expected_reply: bool,
            closed: bool = False,
            resume_silence_watchdog: bool = False,
            on_first_audio: Callable[[float, float], Awaitable[None]] | None = None,
        ) -> None:
            nonlocal active_response
            if resume_silence_watchdog:
                watchdog.pause_for_nudge_audio()
            else:
                watchdog.disarm()
            playback_id = str(uuid4())
            playback_ack = asyncio.Event()
            playback_acks[playback_id] = playback_ack
            speak_started = time.perf_counter()
            logger.info(
                "tts_playback_start call_id=%s playback_id=%s expected_reply=%s text=%r",
                call_id,
                playback_id,
                expected_reply,
                text,
            )
            await emit({"type": "assistant_text", "text": text})
            first_audio_at = None
            try:
                async for chunk in tts.stream_audio(
                    speech_text(text), language=session.state.language.value
                ):
                    if first_audio_at is None:
                        first_audio_at = time.perf_counter()
                        start_playing(playback_id, nudge=resume_silence_watchdog)
                        if on_first_audio is not None:
                            await on_first_audio(speak_started, first_audio_at)
                        await emit({"type": "audio_start", "playback_id": playback_id})
                    await emit_audio(playback_id, chunk)
            except asyncio.CancelledError:
                end_playback(playback_id)
                raise
            except Exception as exc:
                end_playback(playback_id)
                # Adapter errors carry the provider's reason (never a key), so say it.
                logger.warning("tts_failed error=%s", exc)
                await emit({"type": "error", "message": f"TTS failed: {exc}"})
                return
            await emit({"type": "audio_end", "playback_id": playback_id})
            try:
                await asyncio.wait_for(playback_ack.wait(), timeout=30)
            except TimeoutError:
                await emit(
                    {"type": "error", "message": "Browser playback acknowledgement timed out."}
                )
                return
            finally:
                end_playback(playback_id)
            if expected_reply and not closed:
                if resume_silence_watchdog:
                    watchdog.resume_after_nudge()
                else:
                    watchdog.arm(session.state.language)
                await emit({"type": "state", "silence_watchdog_armed": watchdog.armed})

        async def sentence_chunks(
            text_queue: asyncio.Queue[str | None],
        ):
            buffer = ""
            while True:
                chunk = await text_queue.get()
                if chunk is None:
                    break
                if not chunk:
                    continue
                buffer += chunk
                cut_at = 0
                for index, char in enumerate(buffer):
                    if char in ".?!।" and (index + 1 == len(buffer) or buffer[index + 1].isspace()):
                        if char == "." and _ABBREVIATION_END.search(buffer[cut_at : index + 1]):
                            continue  # "Rs. 4,250": keep the amount with its currency
                        sentence = buffer[cut_at : index + 1].strip()
                        if sentence:
                            yield speech_text(sentence) + " "
                        cut_at = index + 1
                if cut_at:
                    buffer = buffer[cut_at:]
            if buffer.strip():
                yield speech_text(buffer.strip())

        async def speak_streamed(
            text_queue: asyncio.Queue[str | None],
            first_text_at: list[float | None],
            reply_ready: asyncio.Future,
            on_first_audio: Callable[[float, float], Awaitable[None]],
        ) -> None:
            playback_id = str(uuid4())
            playback_ack = asyncio.Event()
            playback_acks[playback_id] = playback_ack
            first_audio_at = None
            try:
                async for chunk in tts.stream_audio_chunks(
                    sentence_chunks(text_queue),
                    language=session.state.language.value,
                ):
                    if first_audio_at is None:
                        first_audio_at = time.perf_counter()
                        start_playing(playback_id)
                        await on_first_audio(first_text_at[0] or first_audio_at, first_audio_at)
                        await emit({"type": "audio_start", "playback_id": playback_id})
                    await emit_audio(playback_id, chunk)
            except asyncio.CancelledError:
                end_playback(playback_id)
                raise
            except Exception as exc:
                end_playback(playback_id)
                # Adapter errors carry the provider's reason (never a key), so say it.
                logger.warning("tts_failed error=%s", exc)
                await emit({"type": "error", "message": f"TTS failed: {exc}"})
                return

            if first_audio_at is None:
                end_playback(playback_id)
                await reply_ready
                return
            await emit({"type": "audio_end", "playback_id": playback_id})
            try:
                await asyncio.wait_for(playback_ack.wait(), timeout=30)
            except TimeoutError:
                await emit(
                    {"type": "error", "message": "Browser playback acknowledgement timed out."}
                )
                return
            finally:
                end_playback(playback_id)
            reply = await reply_ready
            if reply is not None and not reply.closed:
                watchdog.arm(session.state.language)
                await emit({"type": "state", "silence_watchdog_armed": watchdog.armed})

        async def reply_to(event) -> None:
            audio_started = [False]
            _REPLY_AUDIO_STARTED.set(audio_started)
            try:
                await reply_to_inner(event)
            except asyncio.CancelledError:
                # Barge-in: keep the cut-off reply in history (or merge the caller's words
                # into the next utterance) so the model does not restart the same reply.
                agent.interrupted(event.utterance_id, audio_started=audio_started[0])
                if agent.final_outcome is not None and not call_over.is_set():
                    # The outcome is recorded: the call ends even if its goodbye was cut.
                    spawn(finish_call("agent_closed"))
                raise

        async def interrupt_active_response() -> bool:
            nonlocal active_response
            task = active_response
            if task is None or task.done():
                return False
            if agent.final_outcome is not None:
                # The call is decided and the goodbye is playing: speech now can neither
                # cut it off nor stop the call from ending.
                return False
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await emit({"type": "barge_in"})
            return True

        async def reply_to_inner(event) -> None:
            if agent.final_outcome is not None:
                await emit({"type": "late_speech_ignored"})
                return
            phase_before = session.state.phase.value
            llm_calls_before = llm.calls
            logger.info(
                "agent_turn_start call_id=%s utterance_id=%s phase=%s",
                call_id,
                event.utterance_id,
                phase_before,
            )
            stream_llm = callable(getattr(llm, "decide_streaming", None))
            stream_tts = callable(getattr(tts, "stream_audio_chunks", None))
            streamed_parts: list[str] = []
            speaker_task: asyncio.Task | None = None
            text_queue: asyncio.Queue[str | None] | None = None
            reply_ready = None
            first_text_at: list[float | None] = [None]
            turn_started_at = time.perf_counter()
            llm.reply_first_token_at = None
            llm.reply_request_ttft_ms = None
            reply = None
            stt_ms = turn_stt_ms.pop(event.utterance_id, None)
            reported = [False]

            async def on_first_audio(first_text: float, first_audio: float) -> None:
                """One latency row per turn, all to the *first* output of each stage."""
                if reported[0]:
                    return
                reported[0] = True
                turn_count[0] += 1
                # None when the application answered before the model (a bare yes or no).
                token_at = getattr(llm, "reply_first_token_at", None)
                request_ttft = getattr(llm, "reply_request_ttft_ms", None)
                latency = {
                    "stt_ms": stt_ms,
                    "llm_first_token_ms": round((token_at - turn_started_at) * 1000)
                    if token_at is not None
                    else None,
                    "llm_request_ttft_ms": round(request_ttft)
                    if request_ttft is not None
                    else None,
                    "tts_ms": round((first_audio - first_text) * 1000),
                    "first_word_ms": round((stt_ms or 0) + (first_audio - turn_started_at) * 1000)
                    if stt_ms is not None
                    else None,
                }
                await emit({"type": "turn_latency", "turn": turn_count[0], **latency})
                logger.info("turn_latency call_id=%s %s", call_id, latency)
                if app.state.database is not None:
                    spawn(save_turn_latency(turn_count[0], latency))

            async def on_response_chunk(chunk: str) -> None:
                # Stamped here, not when the TTS adapter reads it: an adapter still opening its
                # connection reads late, and that wait is part of the TTS time.
                if first_text_at[0] is None and chunk.strip():
                    first_text_at[0] = time.perf_counter()
                streamed_parts.append(chunk)
                await emit({"type": "assistant_text_delta", "text": chunk})
                if text_queue is not None:
                    await text_queue.put(chunk)

            if stream_llm and stream_tts:
                text_queue = asyncio.Queue()
                reply_ready = asyncio.get_running_loop().create_future()
                # Start the TTS WebSocket while the LLM is generating its first text.
                speaker_task = spawn(
                    speak_streamed(text_queue, first_text_at, reply_ready, on_first_audio)
                )
            try:
                reply = await agent.handle_transcript(
                    event,
                    on_response_chunk=on_response_chunk if stream_llm and stream_tts else None,
                )
                if reply_ready is not None and not reply_ready.done():
                    reply_ready.set_result(reply)
                if streamed_parts:
                    await emit({"type": "assistant_text_done"})
                if text_queue is not None:
                    await text_queue.put(None)
                if speaker_task is not None:
                    await speaker_task
            except asyncio.CancelledError:
                if reply_ready is not None and not reply_ready.done():
                    reply_ready.set_result(None)
                if text_queue is not None:
                    await text_queue.put(None)
                if speaker_task is not None and not speaker_task.done():
                    speaker_task.cancel()
                    await asyncio.gather(speaker_task, return_exceptions=True)
                raise
            except Exception as exc:
                if reply_ready is not None and not reply_ready.done():
                    reply_ready.set_result(None)
                if speaker_task is not None and not speaker_task.done():
                    speaker_task.cancel()
                    await asyncio.gather(speaker_task, return_exceptions=True)
                logger.exception("agent_turn_failed call_id=%s", call_id)
                await emit({"type": "error", "message": f"Agent turn failed: {type(exc).__name__}"})
                return
            logger.info(
                "agent_turn_result call_id=%s utterance_id=%s phase_before=%s "
                "phase_after=%s llm_calls=%s reply=%r",
                call_id,
                event.utterance_id,
                phase_before,
                session.state.phase.value,
                llm.calls - llm_calls_before,
                reply.response_text if reply is not None else None,
            )
            if reply is not None and not streamed_parts:
                await speak(
                    reply.response_text,
                    expected_reply=not reply.closed,
                    closed=reply.closed,
                    on_first_audio=on_first_audio,
                )
            if reply is not None and reply.closed:
                await finish_call("agent_closed")

        async def finish_call(reason: str) -> None:
            """The goodbye has played: send the outcome, then stop listening."""
            if call_over.is_set():
                return
            watchdog.disarm()
            outcome = agent.final_outcome
            await emit(
                {
                    "type": "call_closed",
                    "reason": reason,
                    "outcome": outcome.model_dump(mode="json") if outcome else None,
                }
            )
            logger.info("call_closed call_id=%s reason=%s", call_id, reason)
            call_over.set()

        def wait_for_caller() -> None:
            """Restart the silence timer when nothing is playing or being prepared.

            After a barge-in, or a turn with no words, no reply is coming to arm it. Without
            this the call would hang if the caller never finishes a sentence.
            """
            busy = active_response is not None and not active_response.done()
            if not busy and agent.final_outcome is None and not call_over.is_set():
                watchdog.arm(session.state.language)

        async def process_stt() -> None:
            nonlocal active_response
            heard = ""
            async for event in stt.stream_transcripts(
                audio_source(),
                call_id=call_id,
                utterance_id=uuid4(),
                language=session.state.language,
            ):
                elapsed = round((time.perf_counter() - started) * 1000, 1)
                logger.info(
                    "stt_event call_id=%s utterance_id=%s event=%s final=%s confidence=%s text=%r",
                    call_id,
                    event.utterance_id,
                    event.provider_event_type,
                    event.is_final,
                    event.confidence,
                    event.text,
                )
                if event.speech_started or event.provider_event_type == "StartOfTurn":
                    watchdog.disarm()
                    # No cancel here: StartOfTurn also fires for "mm", "yeah" and speaker
                    # echo. The reply is interrupted only once real words are transcribed.
                    await emit({"type": "speech_started", "elapsed_ms": elapsed})
                if (
                    not event.is_final
                    and is_barge_in_speech(event.text)
                    and await interrupt_active_response()
                ):
                    logger.info(
                        "barge_in call_id=%s utterance_id=%s text=%r",
                        call_id,
                        event.utterance_id,
                        event.text,
                    )
                if not event.is_final and event.text.strip() and event.text != heard:
                    heard = event.text  # new words push the timer back: the caller is talking
                    wait_for_caller()
                if event.is_final:
                    heard = ""
                    if not event.text.strip():
                        wait_for_caller()
                        continue
                if event.text.strip():
                    if event.is_final:
                        logger.info(
                            "stt_final call_id=%s utterance_id=%s turn_index=%s "
                            "phase=%s confidence=%s text=%r",
                            call_id,
                            event.utterance_id,
                            event.provider_metadata.get("turn_index"),
                            session.state.phase.value,
                            event.confidence,
                            event.text,
                        )
                    await emit(
                        {
                            "type": "transcript",
                            "text": event.text,
                            "final": event.is_final,
                            "confidence": event.confidence,
                            "elapsed_ms": elapsed,
                        }
                    )
                if event.is_final and playing_ids and is_backchannel(event.text):
                    # "yeah"/"हाँ जी" while the agent is talking is backchannel, not a turn.
                    # Any other time (incl. while the reply is still generating) it is a turn.
                    logger.info(
                        "backchannel_ignored call_id=%s utterance_id=%s text=%r",
                        call_id,
                        event.utterance_id,
                        event.text,
                    )
                    await emit({"type": "backchannel_ignored", "text": event.text})
                    continue
                if event.is_final and agent.final_outcome is not None:
                    logger.info("late_speech_ignored call_id=%s text=%r", call_id, event.text)
                    await emit({"type": "late_speech_ignored"})
                    continue
                if event.is_final:
                    speech_end = speech_clock.last_voice_seconds
                    if speech_end is not None:
                        turn_stt_ms[event.utterance_id] = round(
                            (speech_clock.seconds - speech_end) * 1000
                        )
                    watchdog.observe(event)
                    await interrupt_active_response()
                    active_response = spawn(reply_to(event))

        opening_reply = await agent.start()
        active_response = spawn(speak(opening_reply.response_text, expected_reply=True))
        stt_task = spawn(process_stt())

        async def poll_silence() -> None:
            nonlocal active_response

            async def deliver_nudge(number: int, text: str) -> None:
                await speak(
                    text,
                    expected_reply=True,
                    resume_silence_watchdog=True,
                )
                if number >= settings.silence_max_nudges:
                    reply = await agent.close_unanswered()
                    await speak(reply.response_text, expected_reply=False, closed=True)
                    await finish_call("caller_silence")

            while True:
                await asyncio.sleep(0.1)
                nudge = watchdog.poll()
                if nudge is not None:
                    await emit({"type": "silence_nudge", "number": nudge.number})
                    active_response = spawn(deliver_nudge(nudge.number, nudge.text))
                    await emit({"type": "silence_nudge_audio", "text": nudge.text})

        silence_task = spawn(poll_silence())
        await emit({"type": "started"})
        try:
            await stt_task
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            logger.error("stt_stream_stopped call_id=%s detail=%s", call_id, detail)
            await emit({"type": "error", "message": f"Speech recognition stopped: {detail}"})
            await socket.close(code=1011)
        silence_task.cancel()
        if call_over.is_set():
            # Deepgram has closed its stream; end the browser connection too.
            try:
                await socket.close(code=1000)
            except Exception:
                pass
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await emit({"type": "error", "message": type(exc).__name__})
        except Exception:
            pass
    finally:
        watchdog.disarm()
        for task in background:
            task.cancel()
        if background:
            await asyncio.gather(*background, return_exceptions=True)
