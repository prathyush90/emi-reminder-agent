"""Deepgram Flux v2 turn-based streaming STT adapter."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from collections.abc import AsyncIterable, AsyncIterator
from datetime import UTC, datetime
from statistics import mean
from typing import Any
from urllib.parse import urlencode
from uuid import UUID, uuid4

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from ..domain import Language, TranscriptEvent
from .deepgram_stt import DeepgramSTTError


def _language(values: Any) -> Language | None:
    if isinstance(values, str):
        values = [values]
    if isinstance(values, list):
        normalized = {str(value).casefold().split("-")[0] for value in values}
        if normalized == {"hi"}:
            return Language.HI_IN
        if normalized == {"en"}:
            return Language.EN_IN
    return None


def _turn_language(message: dict[str, Any], words: list[Any], transcript: str) -> Language | None:
    """Choose one dominant language for a completed utterance, not individual words."""
    counts: Counter[Language] = Counter()
    for word in words:
        if isinstance(word, dict):
            language = _language(word.get("language"))
            if language is not None:
                counts[language] += 1
    if counts:
        ranked = counts.most_common()
        if ranked[0][1] >= 2 and (len(ranked) == 1 or ranked[0][1] > ranked[1][1]):
            return ranked[0][0]
        return None

    # A single-word language guess is often just a name or acknowledgement.
    if len(transcript.split()) < 2:
        return None
    return _language(message.get("languages"))


class DeepgramFluxSTTAdapter:
    """Stream PCM16 audio to Flux and normalize its turn events to TranscriptEvent.

    `StartOfTurn` is emitted as a non-final event for immediate barge-in handling.
    Only `EndOfTurn` is marked final and should be dispatched to the conversational agent.
    """

    provider = "deepgram_flux"

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "flux-general-multi",
        language_hints: tuple[str, ...] = ("en", "hi"),
        sample_rate: int = 16000,
        eot_threshold: float = 0.7,
        eot_timeout_ms: int = 5000,
        connect_timeout_seconds: float = 8.0,
        max_audio_chunk_bytes: int = 128 * 1024,
    ) -> None:
        if not api_key.strip():
            raise ValueError("Deepgram API key must not be empty")
        if any(hint not in {"en", "hi"} for hint in language_hints):
            raise ValueError("Flux language hints must contain only en and/or hi")
        if sample_rate not in {8000, 16000, 24000, 44100, 48000}:
            raise ValueError("Flux sample rate must be 8000, 16000, 24000, 44100, or 48000")
        if not 0.5 <= eot_threshold <= 1.0:
            raise ValueError("Flux eot_threshold must be between 0.5 and 1.0")
        if not 500 <= eot_timeout_ms <= 60000:
            raise ValueError("Flux eot_timeout_ms must be between 500 and 60000")
        if connect_timeout_seconds <= 0:
            raise ValueError("Flux websocket timeouts must be positive")
        if max_audio_chunk_bytes < 2:
            raise ValueError("maximum audio chunk size must be positive")
        self._api_key = api_key
        self.model = model
        self.language_hints = language_hints
        self.sample_rate = sample_rate
        self.eot_threshold = eot_threshold
        self.eot_timeout_ms = eot_timeout_ms
        self.connect_timeout_seconds = connect_timeout_seconds
        self.max_audio_chunk_bytes = max_audio_chunk_bytes

    def _url(self) -> str:
        query = urlencode(
            [
                ("model", self.model),
                *(("language_hint", hint) for hint in self.language_hints),
                ("encoding", "linear16"),
                ("sample_rate", str(self.sample_rate)),
                ("eot_threshold", str(self.eot_threshold)),
                ("eot_timeout_ms", str(self.eot_timeout_ms)),
            ]
        )
        return f"wss://api.deepgram.com/v2/listen?{query}"

    async def stream_transcripts(
        self,
        audio_chunks: AsyncIterable[bytes],
        *,
        call_id: UUID,
        utterance_id: UUID,
        language: Language | None = None,
    ) -> AsyncIterator[TranscriptEvent]:
        del language  # The model (and its hints) is configured; a call never forces a language.
        message_queue: asyncio.Queue[str | bytes | Exception | None] = asyncio.Queue(maxsize=32)
        sent_audio_bytes = 0
        close_sent = False

        async with connect(
            self._url(),
            additional_headers={"Authorization": f"Token {self._api_key}"},
            open_timeout=self.connect_timeout_seconds,
            close_timeout=3,
            ping_interval=20,
            ping_timeout=20,
            max_size=2 * 1024 * 1024,
            max_queue=32,
        ) as websocket:

            async def send_audio() -> None:
                nonlocal sent_audio_bytes, close_sent
                try:
                    async for chunk in audio_chunks:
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
                    await websocket.send(json.dumps({"type": "CloseStream"}))
                    close_sent = True
                except Exception:
                    await websocket.close(code=1011, reason="Flux audio sender failed")
                    raise

            async def receive_messages() -> None:
                try:
                    async for raw_message in websocket:
                        await message_queue.put(raw_message)
                except ConnectionClosed as exc:
                    if exc.code not in {1000, 1001}:
                        await message_queue.put(
                            DeepgramSTTError(
                                f"Deepgram Flux websocket closed with status {exc.code}"
                            )
                        )
                except Exception as exc:
                    await message_queue.put(exc)
                finally:
                    if not close_sent:
                        await message_queue.put(
                            DeepgramSTTError(
                                "Deepgram Flux closed the stream before audio input ended "
                                f"(status {websocket.close_code}, "
                                f"reason={websocket.close_reason!r}, "
                                f"audio_bytes_sent={sent_audio_bytes})"
                            )
                        )
                    await message_queue.put(None)

            sender_task = asyncio.create_task(send_audio(), name="flux-audio-sender")
            receiver_task = asyncio.create_task(receive_messages(), name="flux-message-receiver")
            current_utterance_id = utterance_id
            current_turn_index: int | None = None
            revision = 0
            started_at: datetime | None = None
            turn_open = False
            try:
                while True:
                    raw_message = await message_queue.get()
                    if raw_message is None:
                        break
                    if isinstance(raw_message, Exception):
                        raise DeepgramSTTError(
                            "failed while receiving Deepgram Flux events"
                        ) from raw_message
                    if not isinstance(raw_message, str):
                        continue
                    try:
                        message = json.loads(raw_message)
                    except json.JSONDecodeError as exc:
                        raise DeepgramSTTError("Deepgram Flux returned an invalid event") from exc
                    message_type = str(message.get("type") or "")
                    if message_type in {"FatalError", "Error"}:
                        code = str(message.get("code") or "provider_error")
                        raise DeepgramSTTError(f"Deepgram Flux error: {code}")
                    if message_type != "TurnInfo":
                        continue

                    event_type = str(message.get("event") or "")
                    turn_index = message.get("turn_index")
                    if current_turn_index is None:
                        current_turn_index = turn_index
                    elif turn_index is not None and turn_index != current_turn_index:
                        current_turn_index = turn_index
                        current_utterance_id = uuid4()
                        revision = 0
                        started_at = None
                        turn_open = False
                    occurred_at = datetime.now(UTC)
                    if started_at is None:
                        started_at = occurred_at
                    words = message.get("words") or []
                    word_confidences = {
                        f"{word.get('word', '')}@{word.get('start', '')}": float(word["confidence"])
                        for word in words
                        if isinstance(word, dict)
                        and isinstance(word.get("confidence"), (int, float))
                        and word.get("word")
                    }
                    confidence = mean(word_confidences.values()) if word_confidences else None
                    transcript = str(message.get("transcript") or "").strip()
                    language = _turn_language(message, words, transcript)
                    metadata = {
                        key: message[key]
                        for key in (
                            "turn_index",
                            "sequence_id",
                            "audio_window_start",
                            "audio_window_end",
                            "end_of_turn_confidence",
                            "trigger",
                            "languages",
                            "languages_hinted",
                        )
                        if key in message
                    }
                    is_final = event_type == "EndOfTurn"
                    if event_type == "StartOfTurn":
                        turn_open = True
                    elif event_type == "Update" and not turn_open:
                        # A guess made before Flux has decided anyone is speaking (room noise,
                        # speaker echo). It must not interrupt the agent or be shown.
                        continue
                    revision += 1
                    yield TranscriptEvent(
                        call_id=call_id,
                        utterance_id=current_utterance_id,
                        revision=revision - 1,
                        is_final=is_final,
                        text=transcript,
                        confidence=confidence,
                        word_confidences=word_confidences,
                        language=language,
                        started_at=started_at,
                        ended_at=occurred_at if is_final else None,
                        segment_final=is_final,
                        provider_event_type=event_type or message_type,
                        provider_metadata=metadata,
                        speech_started=event_type == "StartOfTurn",
                        speech_final=is_final,
                    )
            finally:
                for task in (sender_task, receiver_task):
                    if not task.done():
                        task.cancel()
                await asyncio.gather(sender_task, receiver_task, return_exceptions=True)
