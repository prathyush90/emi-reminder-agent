from array import array

from emi_agent.application.speech_clock import SpeechClock


def _frames(clock, level, seconds):
    for _ in range(round(seconds / 0.02)):
        clock.add(array("h", [level, -level] * 160).tobytes())


def test_last_voice_is_where_speech_stopped_not_where_audio_is_now():
    clock = SpeechClock()
    _frames(clock, 0, 0.5)
    _frames(clock, 4000, 2.0)
    _frames(clock, 0, 0.8)
    assert round(clock.last_voice_seconds, 2) == 2.5
    assert round(clock.seconds, 2) == 3.3


def test_steady_background_noise_is_not_voice():
    clock = SpeechClock()
    _frames(clock, 200, 1.0)
    assert clock.last_voice_seconds is None
    _frames(clock, 4000, 1.0)
    _frames(clock, 200, 1.0)
    assert round(clock.last_voice_seconds, 2) == 2.0
