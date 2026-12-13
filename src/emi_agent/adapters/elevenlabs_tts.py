"""Streaming ElevenLabs TTS adapter (WebSocket input streaming, raw PCM out)."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
from collections.abc import AsyncIterable, AsyncIterator
from dataclasses import dataclass
from urllib.parse import urlencode

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, WebSocketException

_PCM_RATES = {16000, 22050, 24000, 44100}


class ElevenLabsTTSError(RuntimeError):
    """Raised when ElevenLabs TTS fails before or during an audio turn."""


@dataclass(frozen=True)
class ElevenLabsVoiceSettings:
    stability: float = 0.5
    similarity_boost: float = 0.75
    style: float = 0.0
    use_speaker_boost: bool = True
    speed: float = 1.0

    def payload(self) -> dict[str, float | bool]:
        return {
            "stability": self.stability,
            "similarity_boost": self.similarity_boost,
            "style": self.style,
            "use_speaker_boost": self.use_speaker_boost,
            "speed": self.speed,
        }


class ElevenLabsTTSAdapter:
    """One cancellable ElevenLabs stream-input websocket per turn.

    Text chunks (whole sentences from the agent) are sent as they arrive; audio comes back
    as base64 PCM16 and is yielded as raw bytes. Cancelling the consumer closes the socket.
    """

    def __init__(
        self,
        api_key: str,
        *,
        voice_id: str,
        model: str = "eleven_flash_v2_5",
        sample_rate: int = 24000,
        language_code: str | None = None,
        auto_mode: bool = True,
        voice_settings: ElevenLabsVoiceSettings | None = None,
        timeout_seconds: float = 10.0,
        endpoint: str = "wss://api.elevenlabs.io/v1/text-to-speech",
    ) -> None:
        if not api_key.strip():
            raise ValueError("ElevenLabs API key must not be empty")
        if not voice_id.strip():
            raise ValueError("ElevenLabs voice ID must not be empty")
        if sample_rate not in _PCM_RATES:
            raise ValueError("unsupported ElevenLabs PCM sample rate")
        self._api_key = api_key
        self.voice_id = voice_id.strip()
        self.model = model
        self.sample_rate = sample_rate
        self.language_code = (language_code or "").strip() or None
        self.auto_mode = auto_mode
        self.voice_settings = voice_settings or ElevenLabsVoiceSettings()
        self.timeout_seconds = timeout_seconds
        self.endpoint = endpoint.rstrip("/")

    def stream_audio(self, text: str, *, language: str) -> AsyncIterator[bytes]:
        del language  # One configured voice for both languages, as with Flux.
        return self._stream_text(self._single_text(text))

    def stream_audio_chunks(
        self,
        text_chunks: AsyncIterable[str],
        *,
        language: str,
    ) -> AsyncIterator[bytes]:
        """Send successive text chunks over one turn and yield PCM as it arrives."""
        del language
        return self._stream_text(text_chunks)

    def websocket_url(self) -> str:
        """The stream-input endpoint for the configured voice (no secrets in it)."""
        query: dict[str, str] = {
            "model_id": self.model,
            "output_format": f"pcm_{self.sample_rate}",
            "auto_mode": "true" if self.auto_mode else "false",
        }
        if self.language_code:
            query["language_code"] = self.language_code
        return f"{self.endpoint}/{self.voice_id}/stream-input?{urlencode(query)}"

    @staticmethod
    async def _single_text(text: str) -> AsyncIterator[str]:
        if text.strip():
            yield text

    async def _stream_text(self, text_chunks: AsyncIterable[str]) -> AsyncIterator[bytes]:
        try:
            async with connect(
                self.websocket_url(),
                additional_headers={"xi-api-key": self._api_key},
                open_timeout=self.timeout_seconds,
                close_timeout=1,
                ping_interval=20,
                ping_timeout=20,
                max_size=2**22,
            ) as socket:
                await socket.send(
                    json.dumps({"text": " ", "voice_settings": self.voice_settings.payload()})
                )

                async def send_text() -> None:
                    async for text in text_chunks:
                        if text.strip():
                            # Each chunk ends with one space, as the API expects.
                            await socket.send(json.dumps({"text": text.strip() + " "}))
                    # Empty text ends the input: the rest is generated, then isFinal.
                    await socket.send(json.dumps({"text": ""}))

                sender = asyncio.create_task(send_text(), name="elevenlabs-tts-text-sender")
                receiver = asyncio.create_task(socket.recv(), name="elevenlabs-tts-receiver")
                completed = False
                odd_byte = b""  # PCM16 split across chunks keeps sample alignment
                try:
                    while True:
                        if sender.done() and not sender.cancelled() and sender.exception():
                            raise sender.exception()  # type: ignore[misc]
                        if sender.done():
                            # Quiet while the agent is still writing is expected; the
                            # timeout applies only once all text has been sent.
                            done, _ = await asyncio.wait({receiver}, timeout=self.timeout_seconds)
                            if not done:
                                raise ElevenLabsTTSError(
                                    "ElevenLabs TTS stopped returning audio after the text ended"
                                )
                        else:
                            done, _ = await asyncio.wait(
                                {receiver, sender}, return_when=asyncio.FIRST_COMPLETED
                            )
                            if sender in done and receiver not in done:
                                continue
                        try:
                            message = receiver.result()
                        except ConnectionClosed as exc:
                            if exc.rcvd is not None and exc.rcvd.code != 1000:
                                raise ElevenLabsTTSError(
                                    f"ElevenLabs closed the TTS socket: {exc.rcvd.reason or ''}"
                                ) from exc
                            break
                        receiver = asyncio.create_task(
                            socket.recv(), name="elevenlabs-tts-receiver"
                        )
                        if isinstance(message, bytes):
                            continue
                        try:
                            event = json.loads(message)
                        except json.JSONDecodeError as exc:
                            raise ElevenLabsTTSError(
                                "ElevenLabs returned invalid TTS event JSON"
                            ) from exc
                        if event.get("error"):
                            detail = event.get("message") or ""
                            raise ElevenLabsTTSError(
                                f"ElevenLabs TTS error: {event['error']} {detail}".strip()
                            )
                        audio = event.get("audio")
                        if audio:
                            try:
                                pcm = odd_byte + base64.b64decode(audio)
                            except (binascii.Error, ValueError) as exc:
                                raise ElevenLabsTTSError(
                                    "ElevenLabs returned invalid audio data"
                                ) from exc
                            usable = len(pcm) - len(pcm) % 2
                            pcm, odd_byte = pcm[:usable], pcm[usable:]
                            if pcm:
                                yield pcm
                        if event.get("isFinal"):
                            completed = True
                            break
                    if sender.done() and not sender.cancelled():
                        await sender
                finally:
                    if not receiver.done():
                        receiver.cancel()
                    await asyncio.gather(receiver, return_exceptions=True)
                    if not sender.done():
                        sender.cancel()
                    await asyncio.gather(sender, return_exceptions=True)
                if not completed:
                    raise ElevenLabsTTSError("ElevenLabs closed the TTS turn without isFinal")
        except ElevenLabsTTSError:
            raise
        except TimeoutError as exc:
            raise ElevenLabsTTSError("ElevenLabs TTS turn timed out") from exc
        except WebSocketException as exc:
            raise ElevenLabsTTSError(f"ElevenLabs TTS websocket failed: {exc}") from exc
