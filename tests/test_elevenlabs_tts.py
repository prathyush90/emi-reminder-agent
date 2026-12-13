"""ElevenLabs TTS adapter against a local stand-in for the stream-input websocket."""

from __future__ import annotations

import base64
import json

import pytest
from websockets.asyncio.server import serve

from emi_agent.adapters.elevenlabs_tts import (
    ElevenLabsTTSAdapter,
    ElevenLabsTTSError,
    ElevenLabsVoiceSettings,
)
from emi_agent.adapters.factory import create_tts_adapter
from emi_agent.config import Settings


def test_url_names_voice_model_and_raw_pcm_without_the_key() -> None:
    adapter = ElevenLabsTTSAdapter(
        "secret-key", voice_id="voice123", model="eleven_v4_turbo", language_code="hi"
    )
    url = adapter.websocket_url()
    assert url.startswith("wss://api.elevenlabs.io/v1/text-to-speech/voice123/stream-input?")
    assert "model_id=eleven_v4_turbo" in url
    assert "output_format=pcm_24000" in url
    assert "language_code=hi" in url
    assert "secret-key" not in url


def test_rejects_missing_voice_and_unsupported_rate() -> None:
    with pytest.raises(ValueError, match="voice"):
        ElevenLabsTTSAdapter("key", voice_id=" ")
    with pytest.raises(ValueError, match="sample rate"):
        ElevenLabsTTSAdapter("key", voice_id="v", sample_rate=8000)


def test_settings_require_key_and_voice_for_elevenlabs(monkeypatch) -> None:
    monkeypatch.setenv("TTS_PROVIDER", "elevenlabs")
    monkeypatch.setenv("ELEVENLABS_API_KEY", "")
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "voice123")
    with pytest.raises(ValueError, match="ELEVENLABS_API_KEY"):
        Settings(_env_file=None)
    monkeypatch.setenv("ELEVENLABS_API_KEY", "key")
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "")
    with pytest.raises(ValueError, match="ELEVENLABS_VOICE_ID"):
        Settings(_env_file=None)
    monkeypatch.setenv("ELEVENLABS_VOICE_ID", "voice123")
    monkeypatch.setenv("ELEVENLABS_SPEED", "1.1")
    adapter = create_tts_adapter(Settings(_env_file=None))
    assert isinstance(adapter, ElevenLabsTTSAdapter)
    assert adapter.voice_settings.speed == 1.1


async def _run(handler, chunks: list[str]) -> list[bytes]:
    async with serve(handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        adapter = ElevenLabsTTSAdapter(
            "test-key",
            voice_id="voice123",
            voice_settings=ElevenLabsVoiceSettings(speed=1.1),
            endpoint=f"ws://127.0.0.1:{port}/v1/text-to-speech",
            timeout_seconds=2,
        )

        async def text():
            for chunk in chunks:
                yield chunk

        return [pcm async for pcm in adapter.stream_audio_chunks(text(), language="en-IN")]


async def test_streams_sentences_and_yields_aligned_pcm() -> None:
    received: list[dict] = []
    headers: dict[str, str] = {}
    pcm = bytes(range(10))

    async def handler(socket):
        headers["key"] = socket.request.headers.get("xi-api-key")
        headers["path"] = socket.request.path
        async for message in socket:
            event = json.loads(message)
            received.append(event)
            if event["text"] == "":
                break
        # Audio split at an odd byte: the adapter must keep PCM16 samples whole.
        for part in (pcm[:3], pcm[3:]):
            await socket.send(json.dumps({"audio": base64.b64encode(part).decode()}))
        await socket.send(json.dumps({"audio": None, "isFinal": True}))

    out = await _run(handler, ["Thanks for your time.", " Goodbye."])
    assert headers["key"] == "test-key"
    assert headers["path"].startswith("/v1/text-to-speech/voice123/stream-input?")
    assert received[0]["text"] == " " and received[0]["voice_settings"]["speed"] == 1.1
    assert [e["text"] for e in received[1:]] == ["Thanks for your time. ", "Goodbye. ", ""]
    assert b"".join(out) == pcm
    assert all(len(chunk) % 2 == 0 for chunk in out)


async def test_provider_error_is_raised() -> None:
    async def handler(socket):
        await socket.recv()
        await socket.send(json.dumps({"error": "invalid voice"}))

    with pytest.raises(ElevenLabsTTSError, match="invalid voice"):
        await _run(handler, ["Hello."])


async def test_turn_without_final_marker_is_an_error() -> None:
    async def handler(socket):
        async for message in socket:
            if json.loads(message)["text"] == "":
                break

    with pytest.raises(ElevenLabsTTSError, match="isFinal"):
        await _run(handler, ["Hello."])
