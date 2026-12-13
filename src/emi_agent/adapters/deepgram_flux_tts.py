"""Streaming Deepgram Flux TTS adapter for conversational audio output."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterable, AsyncIterator
from urllib.parse import urlencode

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed, WebSocketException


class DeepgramTTSError(RuntimeError):
    """Raised when Flux TTS fails before or during an audio turn."""


class DeepgramFluxTTSAdapter:
    """One cancellable Flux TTS websocket turn; caller cancellation closes the socket."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = "flux-shreya-hi",
        sample_rate: int = 24000,
        timeout_seconds: float = 10.0,
        endpoint: str = "wss://api.deepgram.com/v2/speak",
    ) -> None:
        if not api_key.strip():
            raise ValueError("Deepgram API key must not be empty")
        if not model.startswith("flux-"):
            raise ValueError("Flux TTS model must start with 'flux-'")
        if sample_rate not in {8000, 16000, 24000, 32000, 44100, 48000}:
            raise ValueError("unsupported Flux TTS sample rate")
        self._api_key = api_key
        self.model = model
        self.sample_rate = sample_rate
        self.timeout_seconds = timeout_seconds
        self.endpoint = endpoint

    def stream_audio(self, text: str, *, language: str) -> AsyncIterator[bytes]:
        del language  # Keep the configured Shreya model ID fixed across language switches.
        return self._stream_text(self._single_text(text))

    def stream_audio_chunks(
        self,
        text_chunks: AsyncIterable[str],
        *,
        language: str,
    ) -> AsyncIterator[bytes]:
        """Send successive LLM text chunks over one Flux TTS turn and yield PCM as it arrives."""
        del language
        return self._stream_text(text_chunks)

    def websocket_url(self) -> str:
        """Return the configured single-voice endpoint for diagnostics and tests."""
        query = urlencode(
            {"model": self.model, "encoding": "linear16", "sample_rate": self.sample_rate}
        )
        return f"{self.endpoint}?{query}"

    @staticmethod
    async def _single_text(text: str) -> AsyncIterator[str]:
        if text.strip():
            yield text

    async def _stream_text(self, text_chunks: AsyncIterable[str]) -> AsyncIterator[bytes]:
        try:
            async with connect(
                self.websocket_url(),
                additional_headers={"Authorization": f"Token {self._api_key}"},
                open_timeout=self.timeout_seconds,
                close_timeout=1,
                ping_interval=20,
                ping_timeout=20,
                max_size=2**20,
            ) as socket:

                async def send_text() -> None:
                    async for text in text_chunks:
                        if text:
                            await socket.send(json.dumps({"type": "Speak", "text": text}))
                    await socket.send(json.dumps({"type": "Flush"}))

                sender = asyncio.create_task(send_text(), name="deepgram-flux-tts-text-sender")
                # While the LLM is still producing text, a quiet receive socket is
                # expected: Flux is waiting for the next Speak message. Apply the
                # provider timeout only after all text has been flushed.
                completed = False
                receiver = asyncio.create_task(
                    socket.recv(), name="deepgram-flux-tts-audio-receiver"
                )
                try:
                    while True:
                        if sender.done() and not sender.cancelled() and sender.exception():
                            raise sender.exception()  # type: ignore[misc]
                        if sender.done():
                            done, _ = await asyncio.wait({receiver}, timeout=self.timeout_seconds)
                            if not done:
                                raise DeepgramTTSError(
                                    "Deepgram Flux TTS stopped returning data after Flush"
                                )
                        else:
                            done, _ = await asyncio.wait(
                                {receiver, sender},
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                            if sender in done and receiver not in done:
                                continue
                        try:
                            message = receiver.result()
                        except ConnectionClosed:
                            if not sender.done():
                                sender.cancel()
                            break
                        receiver = asyncio.create_task(
                            socket.recv(), name="deepgram-flux-tts-audio-receiver"
                        )
                        if isinstance(message, bytes):
                            if message:
                                yield message
                            continue
                        try:
                            event = json.loads(message)
                        except json.JSONDecodeError as exc:
                            raise DeepgramTTSError(
                                "Deepgram returned invalid TTS event JSON"
                            ) from exc
                        if event.get("type") == "Error":
                            raise DeepgramTTSError(
                                "Deepgram Flux TTS error: "
                                f"{event.get('description', 'unknown error')}"
                            )
                        if event.get("type") == "SpeechMetadata":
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
                    raise DeepgramTTSError("Deepgram closed the TTS turn without SpeechMetadata")
        except DeepgramTTSError:
            raise
        except TimeoutError as exc:
            raise DeepgramTTSError("Deepgram Flux TTS turn timed out") from exc
        except WebSocketException as exc:
            raise DeepgramTTSError("Deepgram Flux TTS websocket failed") from exc
