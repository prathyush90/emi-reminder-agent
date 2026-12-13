from __future__ import annotations

from uuid import uuid4

import pytest

from emi_agent.adapters.deepgram_stt import (
    DeepgramSTTAdapter,
    _fallback_final_event,
    _UtteranceBuffer,
)
from emi_agent.application.policy import extract_numeric_mentions, normalize_spoken_numbers
from emi_agent.domain import Language


def _adapter() -> DeepgramSTTAdapter:
    return DeepgramSTTAdapter(api_key="unit-test", keepalive_interval_seconds=0.1)


async def _events(adapter, buffer, call_id, message):
    return [
        event
        async for event in adapter._events_from_message(
            message, accumulator=buffer, call_id=call_id
        )
    ]


@pytest.mark.asyncio
async def test_final_segments_are_buffered_until_utterance_boundary() -> None:
    adapter = _adapter()
    call_id = uuid4()
    utterance_id = uuid4()
    buffer = _UtteranceBuffer(utterance_id=utterance_id)

    first = await _events(
        adapter,
        buffer,
        call_id,
        {
            "type": "Results",
            "is_final": True,
            "speech_final": False,
            "channel": {
                "alternatives": [
                    {
                        "transcript": "I will pay",
                        "confidence": 0.94,
                        "languages": ["en-IN"],
                        "words": [{"word": "pay", "start": 0.8, "confidence": 0.9}],
                    }
                ]
            },
        },
    )
    assert len(first) == 1
    assert not first[0].is_final
    assert first[0].segment_final
    assert first[0].text == "I will pay"
    assert first[0].utterance_id == utterance_id

    last = await _events(
        adapter,
        buffer,
        call_id,
        {
            "type": "Results",
            "is_final": True,
            "speech_final": True,
            "channel": {
                "alternatives": [
                    {
                        "transcript": "on 20 December",
                        "confidence": 0.81,
                        "languages": ["en-IN"],
                        "words": [{"word": "December", "start": 2.0, "confidence": 0.72}],
                    }
                ]
            },
        },
    )
    assert len(last) == 1
    assert last[0].is_final
    assert last[0].segment_final
    assert last[0].speech_final
    assert last[0].text == "I will pay on 20 December"
    assert last[0].confidence == 0.81
    assert last[0].word_confidences["December@2.0"] == 0.72
    assert last[0].language == Language.EN_IN
    assert last[0].started_at is not None
    assert last[0].ended_at is not None


@pytest.mark.asyncio
async def test_utterance_end_flushes_interim_and_next_utterance_gets_new_id() -> None:
    adapter = _adapter()
    call_id = uuid4()
    first_id = uuid4()
    buffer = _UtteranceBuffer(utterance_id=first_id)
    interim = await _events(
        adapter,
        buffer,
        call_id,
        {
            "type": "Results",
            "is_final": False,
            "speech_final": False,
            "channel": {"alternatives": [{"transcript": "हाँ ठीक है", "confidence": 0.7}]},
        },
    )
    assert interim[0].text == "हाँ ठीक है"
    end = await _events(
        adapter,
        buffer,
        call_id,
        {"type": "UtteranceEnd"},
    )
    assert end[0].is_final and end[0].utterance_end
    assert end[0].utterance_id == first_id

    started = await _events(
        adapter,
        buffer,
        call_id,
        {"type": "SpeechStarted"},
    )
    assert started[0].speech_started
    assert started[0].utterance_id != first_id


@pytest.mark.asyncio
async def test_final_alternatives_and_language_are_normalized() -> None:
    adapter = _adapter()
    call_id = uuid4()
    buffer = _UtteranceBuffer(utterance_id=uuid4())
    events = await _events(
        adapter,
        buffer,
        call_id,
        {
            "type": "Results",
            "is_final": True,
            "speech_final": True,
            "channel": {
                "alternatives": [
                    {
                        "transcript": "पंद्रह रुपये",
                        "confidence": 0.8,
                        "languages": ["hi"],
                    },
                    {"transcript": "पचास रुपये", "confidence": 0.3, "languages": ["hi"]},
                ]
            },
        },
    )
    assert events[0].is_final
    assert events[0].text == "पंद्रह रुपये"
    assert events[0].alternatives == ["पचास रुपये"]
    assert events[0].language == Language.HI_IN


@pytest.mark.asyncio
async def test_speech_final_interim_waits_for_stable_final_segment() -> None:
    adapter = _adapter()
    call_id = uuid4()
    buffer = _UtteranceBuffer(utterance_id=uuid4())
    boundary = await _events(
        adapter,
        buffer,
        call_id,
        {
            "type": "Results",
            "is_final": False,
            "speech_final": True,
            "channel": {"alternatives": [{"transcript": "fifteen rupees", "confidence": 0.6}]},
        },
    )
    assert len(boundary) == 1 and not boundary[0].is_final
    assert not boundary[0].segment_final
    assert boundary[0].speech_final

    stable = await _events(
        adapter,
        buffer,
        call_id,
        {
            "type": "Results",
            "is_final": True,
            "speech_final": False,
            "channel": {"alternatives": [{"transcript": "fifty rupees", "confidence": 0.8}]},
        },
    )
    assert len(stable) == 1 and stable[0].is_final
    assert stable[0].segment_final
    assert stable[0].text == "fifty rupees"


def test_missing_boundary_fallback_marks_interim_only_as_unstable() -> None:
    call_id = uuid4()
    interim_only = _UtteranceBuffer(utterance_id=uuid4())
    interim_only.latest_interim = ["I can pay fifteen rupees"]
    uncertain = _fallback_final_event(interim_only, call_id)
    assert uncertain is not None
    assert uncertain.is_final and uncertain.boundary_fallback
    assert not uncertain.segment_final

    stable = _UtteranceBuffer(utterance_id=uuid4())
    stable.final_segments.append(["I can pay fifteen rupees"])
    recovered = _fallback_final_event(stable, call_id)
    assert recovered is not None
    assert recovered.boundary_fallback and recovered.segment_final
    assert _fallback_final_event(stable, call_id) is None


@pytest.mark.asyncio
async def test_provider_metadata_is_exposed_as_a_nonfinal_telemetry_event() -> None:
    adapter = _adapter()
    events = await _events(
        adapter,
        _UtteranceBuffer(utterance_id=uuid4()),
        uuid4(),
        {"type": "Metadata", "request_id": "request-1", "duration": 1.25, "channels": 1},
    )
    assert len(events) == 1
    assert not events[0].is_final
    assert events[0].provider_event_type == "Metadata"
    assert events[0].provider_metadata == {
        "request_id": "request-1",
        "duration": 1.25,
        "channels": 1,
    }


def test_spoken_numeric_alternatives_normalize_for_conflict_checks() -> None:
    assert extract_numeric_mentions("fifteen rupees") == ("15",)
    assert extract_numeric_mentions("fifty rupees") == ("50",)
    assert extract_numeric_mentions("पंद्रह रुपये") == ("15",)
    assert extract_numeric_mentions("₹15,000") == ("15000",)
    assert extract_numeric_mentions("one hundred") == ("100",)
    assert extract_numeric_mentions("one thousand") == ("1000",)
    assert extract_numeric_mentions("one hundred and fifty thousand rupees") == ("150000",)
    assert extract_numeric_mentions("एक लाख पचास हज़ार रुपये") == ("150000",)
    assert normalize_spoken_numbers("fifteen thousand rupees") == "15000 rupees"
    assert normalize_spoken_numbers("twenty fifth of December") == "25 of December"
