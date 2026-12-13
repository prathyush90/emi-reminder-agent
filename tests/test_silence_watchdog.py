from __future__ import annotations

from uuid import uuid4

from emi_agent.application.silence import SilenceWatchdog
from emi_agent.domain import Language, TranscriptEvent


def _speech_started(*, provider_event_type: str | None = None) -> TranscriptEvent:
    return TranscriptEvent(
        call_id=uuid4(),
        utterance_id=uuid4(),
        speech_started=provider_event_type is None,
        provider_event_type=provider_event_type,
    )


def test_watchdog_prompts_after_five_seconds_then_repeats_at_ten_seconds() -> None:
    watchdog = SilenceWatchdog()
    watchdog.arm(Language.EN_IN, now=10.0)

    assert watchdog.poll(now=14.999) is None
    first = watchdog.poll(now=15.0)
    assert first is not None
    assert first.number == 1
    assert first.text == "Hello, are you still there?"
    assert watchdog.poll(now=19.999) is None

    second = watchdog.poll(now=20.0)
    assert second is not None
    assert second.number == 2
    assert watchdog.poll(now=100.0) is None
    assert not watchdog.armed


def test_watchdog_uses_hindi_prompt_and_disarms_on_nova_speech_start() -> None:
    watchdog = SilenceWatchdog()
    watchdog.arm(Language.HI_IN, now=0.0)
    assert watchdog.poll(now=5.0).text == "नमस्ते, क्या आप अभी भी सुन रहे हैं?"
    watchdog.observe(_speech_started())

    assert not watchdog.armed
    assert watchdog.poll(now=20.0) is None


def test_watchdog_disarms_on_flux_start_of_turn() -> None:
    watchdog = SilenceWatchdog()
    watchdog.arm(Language.EN_IN, now=0.0)
    watchdog.observe(_speech_started(provider_event_type="StartOfTurn"))

    assert watchdog.poll(now=10.0) is None


def test_watchdog_disarms_on_nonempty_transcript_before_explicit_speech_start() -> None:
    watchdog = SilenceWatchdog()
    watchdog.arm(Language.EN_IN, now=0.0)
    watchdog.observe(
        TranscriptEvent(
            call_id=uuid4(),
            utterance_id=uuid4(),
            text="yes",
        )
    )

    assert watchdog.poll(now=10.0) is None


def test_watchdog_does_not_fire_unless_armed_for_a_response() -> None:
    watchdog = SilenceWatchdog()
    assert watchdog.poll(now=10_000.0) is None


def test_watchdog_resumes_after_first_nudge_without_resetting_repeat_limit() -> None:
    watchdog = SilenceWatchdog()
    watchdog.arm(Language.EN_IN, now=0.0)
    assert watchdog.poll(now=5.0).number == 1
    watchdog.pause_for_nudge_audio()
    watchdog.resume_after_nudge(now=6.0)

    assert watchdog.poll(now=9.999) is None
    assert watchdog.poll(now=10.0).number == 2
    watchdog.disarm()
    watchdog.resume_after_nudge(now=12.0)
    assert not watchdog.armed
