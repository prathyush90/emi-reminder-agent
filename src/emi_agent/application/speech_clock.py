"""When the caller last made a sound, measured from the audio itself.

Flux does not say where speech ended: ``audio_window_end`` is only how far it has processed,
which is already past the pause it waited for. Used for the STT latency figure only; it
never decides when a turn ends.
"""

from __future__ import annotations

from array import array
from math import sqrt

FRAME_SECONDS = 0.02
# Quietest level counted as voice, and how far above the background it must be.
_MIN_RMS = 150.0
_OVER_NOISE = 3.0
# The background estimate drops to a quieter frame at once and climbs about 2% a second.
_NOISE_RISE = 1.0004


class SpeechClock:
    """Fed every 20 ms PCM16 frame; knows the time received and when voice was last heard."""

    def __init__(self) -> None:
        self.seconds = 0.0
        self.last_voice_seconds: float | None = None
        self._noise: float | None = None

    def add(self, frame: bytes) -> None:
        self.seconds += FRAME_SECONDS
        samples = array("h", frame)
        rms = sqrt(sum(sample * sample for sample in samples) / len(samples))
        if self._noise is None or rms < self._noise:
            self._noise = rms
        else:
            self._noise = max(self._noise, 1.0) * _NOISE_RISE
        if rms > max(_MIN_RMS, self._noise * _OVER_NOISE):
            self.last_voice_seconds = self.seconds
