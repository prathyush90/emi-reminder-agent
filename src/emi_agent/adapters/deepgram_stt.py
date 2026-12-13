"""Deepgram Nova streaming STT normalized to complete bilingual utterance events."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlencode
from uuid import UUID, uuid4

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from ..domain import Language, TranscriptEvent


class DeepgramSTTError(RuntimeError):
    """Provider-side STT failure safe to surface without audio or credentials."""


@dataclass
class _UtteranceBuffer:
    utterance_id: UUID
    default_language: Language | None = None
    started_at: datetime | None = None
    revision: int = 0
    final_segments: list[list[str]] = field(default_factory=list)
    confidence_values: list[float] = field(default_factory=list)
    word_confidences: dict[str, float] = field(default_factory=dict)
    language_votes: Counter[str] = field(default_factory=Counter)
    latest_interim: list[str] = field(default_factory=list)
    interim_confidence: float | None = None
    interim_word_confidences: dict[str, float] = field(default_factory=dict)
    interim_language: str | None = None
    boundary_seen: bool = False
    completed: bool = False

    def restart(self, utterance_id: UUID) -> None:
        self.utterance_id = utterance_id
        self.started_at = None
        self.revision = 0
        self.final_segments.clear()
        self.confidence_values.clear()
        self.word_confidences.clear()
        self.language_votes.clear()
        self.latest_interim.clear()
        self.interim_confidence = None
        self.interim_word_confidences.clear()
        self.interim_language = None
        self.boundary_seen = False
        self.completed = False

    @property
    def primary_text(self) -> str:
        return " ".join(segment[0] for segment in self.final_segments if segment and segment[0])

    def candidate_texts(self, live: list[str] | None = None) -> list[str]:
        primary = self.primary_text
        if live and live[0]:
            primary = " ".join(part for part in (primary, live[0]) if part)
        candidates = [primary]
        max_alternatives = max((len(segment) for segment in self.final_segments), default=0)
        if live:
            max_alternatives = max(max_alternatives, len(live))
        for index in range(1, max_alternatives):
            parts = [
                segment[index]
                for segment in self.final_segments
                if len(segment) > index and segment[index]
            ]
            if live and len(live) > index and live[index]:
                parts.append(live[index])
            candidate = " ".join(parts)
            if candidate and candidate != primary and candidate not in candidates:
                candidates.append(candidate)
        return candidates

    def event(
        self,
        *,
        call_id: UUID,
        final: bool,
        speech_started: bool = False,
        speech_final: bool = False,
        utterance_end: bool = False,
        segment_final: bool = False,
        provider_event_type: str | None = None,
        provider_metadata: dict[str, Any] | None = None,
        boundary_fallback: bool = False,
        live: list[str] | None = None,
        live_confidence: float | None = None,
        live_word_confidences: dict[str, float] | None = None,
        live_language: str | None = None,
    ) -> TranscriptEvent:
        occurred_at = datetime.now(UTC)
        if self.started_at is None:
            self.started_at = occurred_at
        candidates = self.candidate_texts(live)
        confidence_pool = list(self.confidence_values)
        if live_confidence is not None:
            confidence_pool.append(live_confidence)
        if not final and self.interim_confidence is not None:
            confidence_pool.append(self.interim_confidence)
        languages = self.language_votes.copy()
        if live_language:
            languages[live_language] += 1
        if not languages and self.interim_language:
            languages[self.interim_language] += 1
        detected_language = languages.most_common(1)[0][0] if languages else ""
        normalized_language = _normalize_language(detected_language)
        if normalized_language is None:
            normalized_language = _normalize_language(self.interim_language or "")
        if normalized_language is None:
            normalized_language = self.default_language
        word_confidences = dict(self.word_confidences)
        if not final:
            word_confidences.update(self.interim_word_confidences)
        if live_word_confidences:
            word_confidences.update(live_word_confidences)
        self.revision += 1
        return TranscriptEvent(
            call_id=call_id,
            utterance_id=self.utterance_id,
            revision=self.revision - 1,
            is_final=final,
            text=candidates[0] if candidates else "",
            alternatives=candidates[1:],
            confidence=min(confidence_pool) if confidence_pool else None,
            word_confidences=word_confidences,
            language=normalized_language,
            started_at=self.started_at,
            ended_at=occurred_at if final else None,
            speech_started=speech_started,
            speech_final=speech_final,
            utterance_end=utterance_end,
            segment_final=segment_final,
            provider_event_type=provider_event_type,
            provider_metadata=provider_metadata or {},
            boundary_fallback=boundary_fallback,
        )


def _fallback_final_event(accumulator: _UtteranceBuffer, call_id: UUID) -> TranscriptEvent | None:
    """Close a stalled/ended utterance and mark whether stable text was available."""
    if accumulator.completed or not (accumulator.final_segments or accumulator.latest_interim):
        return None
    event = accumulator.event(
        call_id=call_id,
        final=True,
        segment_final=bool(accumulator.final_segments),
        boundary_fallback=True,
    )
    accumulator.completed = True
    return event


class DeepgramSTTAdapter:
    """One websocket per live audio stream; language auto-detect handles code-switches.

    Audio must already be mono, 16-bit signed PCM at `sample_rate`. Endpointing emits one
    stable final `TranscriptEvent` per user utterance; intermediate Deepgram final segments
    are buffered so they cannot dispatch partial intent to the agent.
    """

    provider = "deepgram"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "nova-3",
        sample_rate: int = 16000,
        endpointing_ms: int = 500,
        utterance_end_ms: int = 1000,
        boundary_fallback_ms: int = 1500,
        connect_timeout_seconds: float = 8.0,
        keepalive_interval_seconds: float = 5.0,
        max_audio_chunk_bytes: int = 128 * 1024,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Deepgram API key must not be empty")
        if (
            sample_rate <= 0
            or endpointing_ms <= 0
            or utterance_end_ms <= 0
            or boundary_fallback_ms <= 0
        ):
            raise ValueError("sample rate and endpointing durations must be positive")
        if max_audio_chunk_bytes < 2:
            raise ValueError("maximum audio chunk size must be positive")
        if connect_timeout_seconds <= 0 or keepalive_interval_seconds <= 0:
            raise ValueError("Deepgram websocket timeouts must be positive")
        self._api_key = api_key
        self.model = model
        self.sample_rate = sample_rate
        self.endpointing_ms = endpointing_ms
        self.utterance_end_ms = utterance_end_ms
        self.boundary_fallback_ms = boundary_fallback_ms
        self.connect_timeout_seconds = connect_timeout_seconds
        self.keepalive_interval_seconds = keepalive_interval_seconds
        self.max_audio_chunk_bytes = max_audio_chunk_bytes

    def _url(self, language: Language | None = None) -> str:
        language_code = {
            Language.EN_IN: "en-IN",
            Language.HI_IN: "hi",
        }.get(language)
        query: list[tuple[str, str]] = [("model", self.model)]
        if language_code:
            query.append(("language", language_code))
        else:
            query.append(("language", "multi"))
        query.extend(
            [
                ("encoding", "linear16"),
                ("sample_rate", str(self.sample_rate)),
                ("channels", "1"),
                ("interim_results", "true"),
                ("punctuate", "true"),
                ("smart_format", "true"),
                ("endpointing", str(self.endpointing_ms)),
                ("utterance_end_ms", str(self.utterance_end_ms)),
                ("vad_events", "true"),
            ]
        )
        return "wss://api.deepgram.com/v1/listen?" + urlencode(query)

    async def stream_transcripts(
        self,
        audio_chunks: AsyncIterable[bytes],
        *,
        call_id: UUID,
        utterance_id: UUID,
        language: Language | None = None,
    ) -> AsyncIterator[TranscriptEvent]:
        # Language unset matches the reference bilingual implementation: one
        # Nova-3 multilingual stream for the entire call.
        message_queue: asyncio.Queue[str | bytes | Exception | None] = asyncio.Queue(maxsize=32)
        accumulator = _UtteranceBuffer(utterance_id=utterance_id, default_language=language)

        async with connect(
            self._url(language),
            additional_headers={"Authorization": f"Token {self._api_key}"},
            open_timeout=self.connect_timeout_seconds,
            close_timeout=3,
            ping_interval=20,
            ping_timeout=20,
            max_size=2 * 1024 * 1024,
            max_queue=32,
        ) as websocket:
            close_sent = False
            sent_audio_bytes = 0

            async def send_audio() -> None:
                nonlocal close_sent, sent_audio_bytes
                audio_iterator = audio_chunks.__aiter__()
                next_audio = asyncio.create_task(anext(audio_iterator))
                try:
                    while True:
                        done, _ = await asyncio.wait(
                            {next_audio}, timeout=self.keepalive_interval_seconds
                        )
                        if not done:
                            await websocket.send(json.dumps({"type": "KeepAlive"}))
                            continue
                        try:
                            chunk = next_audio.result()
                        except StopAsyncIteration:
                            await websocket.send(json.dumps({"type": "CloseStream"}))
                            close_sent = True
                            return
                        next_audio = asyncio.create_task(anext(audio_iterator))
                        if not chunk:
                            continue
                        if not isinstance(chunk, bytes):
                            raise TypeError("audio frames must be bytes")
                        if len(chunk) > self.max_audio_chunk_bytes:
                            raise ValueError("audio frame exceeded configured maximum size")
                        if len(chunk) % 2:
                            raise ValueError(
                                "linear16 audio frames must contain an even byte count"
                            )
                        await websocket.send(chunk)
                        sent_audio_bytes += len(chunk)
                except Exception:
                    await websocket.close(code=1011, reason="audio sender failed")
                    raise
                finally:
                    if not next_audio.done():
                        next_audio.cancel()
                    await asyncio.gather(next_audio, return_exceptions=True)

            async def receive_messages() -> None:
                try:
                    async for raw_message in websocket:
                        await message_queue.put(raw_message)
                except ConnectionClosed as exc:
                    if exc.code not in {1000, 1001}:
                        await message_queue.put(
                            DeepgramSTTError(f"Deepgram websocket closed with status {exc.code}")
                        )
                except Exception as exc:
                    await message_queue.put(exc)
                finally:
                    if not close_sent:
                        await message_queue.put(
                            DeepgramSTTError(
                                "Deepgram closed the stream unexpectedly "
                                f"before audio input ended (status {websocket.close_code}, "
                                f"reason={websocket.close_reason!r}, "
                                f"audio_bytes_sent={sent_audio_bytes})"
                            )
                        )
                    await message_queue.put(None)

            sender_task = asyncio.create_task(send_audio(), name="deepgram-audio-sender")
            receiver_task = asyncio.create_task(
                receive_messages(), name="deepgram-message-receiver"
            )
            fallback_deadline: float | None = None

            try:
                while True:
                    if fallback_deadline is None:
                        raw_message = await message_queue.get()
                    else:
                        timeout = max(0.0, fallback_deadline - asyncio.get_running_loop().time())
                        try:
                            raw_message = await asyncio.wait_for(message_queue.get(), timeout)
                        except TimeoutError:
                            fallback_event = _fallback_final_event(accumulator, call_id)
                            if fallback_event is not None:
                                yield fallback_event
                            fallback_deadline = None
                            continue
                    if raw_message is None:
                        fallback_event = _fallback_final_event(accumulator, call_id)
                        if fallback_event is not None:
                            yield fallback_event
                        break
                    if isinstance(raw_message, Exception):
                        raise DeepgramSTTError(
                            "failed while receiving Deepgram events"
                        ) from raw_message
                    if not isinstance(raw_message, str):
                        continue
                    try:
                        message = json.loads(raw_message)
                    except json.JSONDecodeError as exc:
                        raise DeepgramSTTError("Deepgram returned an invalid event") from exc
                    if message.get("type") == "SpeechStarted":
                        fallback_deadline = None
                    async for event in self._events_from_message(
                        message,
                        accumulator=accumulator,
                        call_id=call_id,
                    ):
                        yield event
                    if message.get("type") in {"Results", None}:
                        if accumulator.completed:
                            fallback_deadline = None
                        elif (
                            accumulator.boundary_seen
                            or accumulator.final_segments
                            or accumulator.latest_interim
                        ):
                            fallback_deadline = (
                                asyncio.get_running_loop().time() + self.boundary_fallback_ms / 1000
                            )
            finally:
                if not sender_task.done():
                    sender_task.cancel()
                    await asyncio.gather(sender_task, return_exceptions=True)
                if not close_sent:
                    try:
                        await websocket.send(json.dumps({"type": "CloseStream"}))
                    except Exception:
                        pass
                if not receiver_task.done():
                    receiver_task.cancel()
                await asyncio.gather(receiver_task, return_exceptions=True)
                if sender_task.done() and not sender_task.cancelled():
                    sender_error = sender_task.exception()
                    if sender_error is not None and not isinstance(
                        sender_error, asyncio.CancelledError
                    ):
                        raise DeepgramSTTError(
                            "failed while sending audio to Deepgram"
                        ) from sender_error

    async def _events_from_message(
        self,
        message: dict[str, Any],
        *,
        accumulator: _UtteranceBuffer,
        call_id: UUID,
    ) -> AsyncIterator[TranscriptEvent]:
        message_type = message.get("type")
        if message_type == "Error":
            code = str(message.get("code") or message.get("variant") or "provider_error")
            raise DeepgramSTTError(f"Deepgram STT error: {code}")
        if message_type == "Metadata":
            safe_metadata = {
                key: message[key]
                for key in ("request_id", "duration", "channels")
                if isinstance(message.get(key), (str, int, float))
            }
            yield accumulator.event(
                call_id=call_id,
                final=False,
                provider_event_type="Metadata",
                provider_metadata=safe_metadata,
            )
            return
        if message_type == "SpeechStarted":
            if (
                not accumulator.completed
                and accumulator.boundary_seen
                and (accumulator.primary_text or accumulator.latest_interim)
            ):
                yield accumulator.event(
                    call_id=call_id,
                    final=True,
                    speech_final=True,
                    utterance_end=True,
                    live=accumulator.latest_interim or None,
                    live_confidence=accumulator.interim_confidence,
                    live_word_confidences=accumulator.interim_word_confidences,
                    live_language=accumulator.interim_language,
                )
                accumulator.completed = True
            if accumulator.completed:
                accumulator.restart(uuid4())
            yield accumulator.event(call_id=call_id, final=False, speech_started=True)
            return
        if message_type == "UtteranceEnd":
            if accumulator.completed:
                return
            if accumulator.primary_text or accumulator.latest_interim:
                yield accumulator.event(
                    call_id=call_id,
                    final=True,
                    speech_final=True,
                    utterance_end=True,
                    live=accumulator.latest_interim or None,
                    live_confidence=accumulator.interim_confidence,
                    live_word_confidences=accumulator.interim_word_confidences,
                    live_language=accumulator.interim_language,
                )
                accumulator.completed = True
            else:
                yield accumulator.event(call_id=call_id, final=False, utterance_end=True)
            return
        if message_type not in {"Results", None}:
            return
        if accumulator.completed:
            accumulator.restart(uuid4())

        channel = message.get("channel") or {}
        alternatives = channel.get("alternatives") or []
        if not alternatives:
            return
        segment_candidates = [str(item.get("transcript") or "").strip() for item in alternatives]
        segment_candidates = [item for item in segment_candidates if item]
        if not segment_candidates:
            if message.get("speech_final"):
                if accumulator.primary_text or accumulator.latest_interim:
                    yield accumulator.event(
                        call_id=call_id,
                        final=True,
                        segment_final=True,
                        speech_final=True,
                        live=accumulator.latest_interim or None,
                        live_confidence=accumulator.interim_confidence,
                        live_word_confidences=accumulator.interim_word_confidences,
                        live_language=accumulator.interim_language,
                    )
                accumulator.completed = True
            return
        top_alternative = alternatives[0]
        confidence = _as_confidence(top_alternative.get("confidence"))
        word_confidences = _word_confidences(top_alternative.get("words") or [])
        detected = _detected_language(top_alternative)
        is_segment_final = bool(message.get("is_final"))
        if message.get("speech_final"):
            accumulator.boundary_seen = True
        is_utterance_final = is_segment_final and accumulator.boundary_seen

        if is_segment_final:
            accumulator.final_segments.append(segment_candidates)
            if confidence is not None:
                accumulator.confidence_values.append(confidence)
            accumulator.word_confidences.update(word_confidences)
            if detected:
                accumulator.language_votes[detected] += max(
                    1, len(top_alternative.get("words") or [])
                )
            accumulator.latest_interim.clear()
            accumulator.interim_confidence = None
            accumulator.interim_word_confidences.clear()
            accumulator.interim_language = None
            live = None
        else:
            accumulator.latest_interim = segment_candidates
            accumulator.interim_confidence = confidence
            accumulator.interim_word_confidences = word_confidences
            accumulator.interim_language = detected
            live = segment_candidates

        if is_utterance_final:
            yield accumulator.event(
                call_id=call_id,
                final=True,
                segment_final=True,
                speech_final=True,
                live=live,
                live_confidence=confidence if not is_segment_final else None,
                live_word_confidences=word_confidences if not is_segment_final else None,
                live_language=detected if not is_segment_final else None,
            )
            accumulator.completed = True
        else:
            yield accumulator.event(
                call_id=call_id,
                final=False,
                segment_final=is_segment_final,
                speech_final=bool(message.get("speech_final")),
                live=live,
                live_confidence=confidence if not is_segment_final else None,
                live_word_confidences=word_confidences if not is_segment_final else None,
                live_language=detected if not is_segment_final else None,
            )


def _as_confidence(value: Any) -> float | None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    if not 0 <= value <= 1:
        return None
    return float(value)


def _word_confidences(words: list[dict[str, Any]]) -> dict[str, float]:
    result: dict[str, float] = {}
    for index, word in enumerate(words):
        confidence = _as_confidence(word.get("confidence"))
        token = str(word.get("punctuated_word") or word.get("word") or "").strip()
        start = word.get("start")
        if confidence is None or not token:
            continue
        key = f"{token}@{start}" if isinstance(start, (int, float)) else f"{token}#{index}"
        result[key] = confidence
    return result


def _detected_language(alternative: dict[str, Any]) -> str | None:
    languages = alternative.get("languages")
    if isinstance(languages, list) and languages:
        return str(languages[0])
    words = alternative.get("words") or []
    counts = Counter(
        str(word.get("language"))
        for word in words
        if isinstance(word, dict) and word.get("language")
    )
    return counts.most_common(1)[0][0] if counts else None


def _normalize_language(value: str) -> Language | None:
    base = value.casefold().split("-", maxsplit=1)[0]
    if base == "en":
        return Language.EN_IN
    if base == "hi":
        return Language.HI_IN
    return None
