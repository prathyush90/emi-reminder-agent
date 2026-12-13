"""Caller-response silence timer, armed by the voice supervisor after agent playback."""

from __future__ import annotations

import time
from dataclasses import dataclass

from ..domain import Language, TranscriptEvent


@dataclass(frozen=True)
class SilenceNudge:
    """A distinct bilingual prompt due because an expected caller reply is silent."""

    number: int
    text: str
    due_at: float


class SilenceWatchdog:
    """Issue at most two prompts while an agent turn is waiting for caller speech.

    The voice supervisor calls `arm` only after playback finishes and a response is
    expected, polls `poll`, and passes incoming transcript events to `observe`.
    The timer is independent of provider-specific STT implementations.
    """

    def __init__(
        self,
        *,
        first_nudge_after_ms: int = 5000,
        repeat_nudge_after_ms: int = 5000,
        max_nudges: int = 2,
    ) -> None:
        if first_nudge_after_ms <= 0 or repeat_nudge_after_ms <= 0 or max_nudges < 1:
            raise ValueError("silence nudge timing and count must be positive")
        self.first_nudge_after_seconds = first_nudge_after_ms / 1000
        self.repeat_nudge_after_seconds = repeat_nudge_after_ms / 1000
        self.max_nudges = max_nudges
        self._language: Language | None = None
        self._armed_at: float | None = None
        self._last_nudge_at: float | None = None
        self._nudge_count = 0

    @property
    def armed(self) -> bool:
        return self._armed_at is not None and self._nudge_count < self.max_nudges

    @property
    def nudge_count(self) -> int:
        return self._nudge_count

    def arm(self, language: Language, *, now: float | None = None) -> None:
        """Start waiting for a caller response after agent audio has finished."""
        self._language = language
        self._armed_at = time.monotonic() if now is None else now
        self._last_nudge_at = None
        self._nudge_count = 0

    def resume_after_nudge(self, *, now: float | None = None) -> None:
        """Resume after the prompt audio, preserving the one-repeat limit."""
        if self._language is None or self._nudge_count >= self.max_nudges:
            return
        current = time.monotonic() if now is None else now
        self._armed_at = current

    def pause_for_nudge_audio(self) -> None:
        """Pause polling while a nudge plays without resetting its total-silence clock."""
        self._armed_at = None

    def disarm(self) -> None:
        """Stop the timer when a reply is no longer expected."""
        self._armed_at = None
        self._last_nudge_at = None

    def observe(self, event: TranscriptEvent) -> None:
        """Disarm on speech-start, transcript text, or a finalized audio segment."""
        if (
            event.speech_started
            or event.provider_event_type == "StartOfTurn"
            or bool(event.text.strip())
            or event.segment_final
        ):
            self.disarm()

    def poll(self, *, now: float | None = None) -> SilenceNudge | None:
        """Return a nudge when the configured caller-silence interval has elapsed."""
        if not self.armed or self._armed_at is None or self._language is None:
            return None
        current = time.monotonic() if now is None else now
        if self._last_nudge_at is None:
            anchor = self._armed_at
            interval = self.first_nudge_after_seconds
        else:
            anchor = self._last_nudge_at
            interval = self.repeat_nudge_after_seconds
        due_at = anchor + interval
        if current < due_at:
            return None
        self._nudge_count += 1
        self._last_nudge_at = current
        if self._language == Language.EN_IN:
            prompt = (
                "Hello, are you still there?"
                if self._nudge_count == 1
                else "I'm having a little trouble hearing you. "
                "Would you like me to call back later?"
            )
        else:
            prompt = (
                "नमस्ते, क्या आप अभी भी सुन रहे हैं?"
                if self._nudge_count == 1
                else "मुझे आपकी आवाज़ ठीक से सुनाई नहीं दे रही। क्या मैं आपको बाद में कॉल करूँ?"
            )
        return SilenceNudge(number=self._nudge_count, text=prompt, due_at=due_at)
