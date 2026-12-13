from __future__ import annotations

import json
from urllib.parse import parse_qs, urlparse
from uuid import uuid4

import pytest
from websockets.asyncio.server import serve

from emi_agent.adapters.deepgram_flux_stt import DeepgramFluxSTTAdapter, _language
from emi_agent.adapters.deepgram_stt import DeepgramSTTAdapter
from emi_agent.adapters.factory import create_stt_adapter
from emi_agent.adapters.fakes import FakeSTTAdapter
from emi_agent.config import Settings
from emi_agent.domain import Language


def _adapter(**overrides) -> DeepgramFluxSTTAdapter:
    return DeepgramFluxSTTAdapter(api_key="unit-test", **overrides)


def test_flux_uses_multilingual_v2_endpoint_without_forcing_a_language() -> None:
    parsed = urlparse(_adapter()._url())
    query = parse_qs(parsed.query)

    assert parsed.path == "/v2/listen"
    assert query["model"] == ["flux-general-multi"]
    assert query["encoding"] == ["linear16"]
    assert query["sample_rate"] == ["16000"]
    assert query["eot_threshold"] == ["0.7"]
    assert query["eot_timeout_ms"] == ["5000"]
    assert "language" not in query
    assert query["language_hint"] == ["en", "hi"]


@pytest.mark.parametrize(
    ("message_languages", "expected"),
    [
        # Mixed metadata names no single language: it must not switch the call (a Hindi name
        # inside an English sentence used to flip the whole call to Hindi).
        (["en", "hi"], None),
        (["en"], Language.EN_IN),
        (["hi-IN"], Language.HI_IN),
        ([], None),
    ],
)
def test_flux_language_metadata_maps_supported_app_languages(message_languages, expected) -> None:
    assert _language(message_languages) == expected


@pytest.mark.parametrize(
    "kwargs",
    [
        {"eot_threshold": 0.49},
        {"eot_threshold": 1.01},
        {"eot_timeout_ms": 499},
        {"eot_timeout_ms": 60001},
    ],
)
def test_flux_rejects_out_of_range_turn_settings(kwargs) -> None:
    with pytest.raises(ValueError):
        _adapter(**kwargs)


def test_stt_factory_selects_configured_adapter() -> None:
    default_settings = Settings(_env_file=None, deepgram_api_key="unit-test")
    flux_settings = Settings(
        _env_file=None,
        stt_language="multi",
        stt_provider="deepgram_flux",
        deepgram_api_key="unit-test",
    )
    nova_settings = Settings(
        _env_file=None,
        stt_provider="deepgram",
        deepgram_api_key="unit-test",
    )
    fake_settings = Settings(_env_file=None, stt_provider="fake")

    assert default_settings.stt_provider == "deepgram_flux"
    flux_adapter = create_stt_adapter(flux_settings)
    assert isinstance(flux_adapter, DeepgramFluxSTTAdapter)
    assert flux_adapter.language_hints == ("en", "hi")
    assert flux_adapter.model == "flux-general-multi"
    english = create_stt_adapter(default_settings)
    assert english.model == "flux-general-en" and "language_hint" not in english._url()
    assert isinstance(create_stt_adapter(nova_settings), DeepgramSTTAdapter)
    assert isinstance(create_stt_adapter(fake_settings), FakeSTTAdapter)


async def test_words_guessed_before_the_turn_starts_are_not_passed_on(monkeypatch) -> None:
    """Flux can send a word for room noise before it decides that anyone is speaking."""
    script = [
        ("Update", 0, "two"),
        ("StartOfTurn", 0, "Yes"),
        ("Update", 0, "Yes this is"),
        ("EndOfTurn", 0, "Yes, this is Asha."),
        ("Update", 1, "two"),
    ]

    async def flux(websocket) -> None:
        for event, turn, text in script:
            await websocket.send(
                json.dumps(
                    {"type": "TurnInfo", "event": event, "turn_index": turn, "transcript": text}
                )
            )
        await websocket.recv()  # "CloseStream": the caller's audio has ended
        await websocket.close()

    async def no_audio():
        return
        yield b""

    async with serve(flux, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        adapter = _adapter()
        monkeypatch.setattr(adapter, "_url", lambda: f"ws://127.0.0.1:{port}")
        heard = [
            (event.provider_event_type, event.text)
            async for event in adapter.stream_transcripts(
                no_audio(), call_id=uuid4(), utterance_id=uuid4(), language=Language.EN_IN
            )
        ]

    assert heard == [(event, text) for event, _, text in script[1:4]]
