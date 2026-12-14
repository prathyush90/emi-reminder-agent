"""Provider and persistence interfaces; implementations stay replaceable."""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator
from datetime import datetime
from typing import Protocol
from uuid import UUID

from .domain import (
    AgentContext,
    Ask,
    BorrowerRecord,
    CallEvent,
    Decision,
    HandoffRequest,
    HandoffResult,
    Language,
    OutcomeRecord,
    PaymentLinkRequest,
    PaymentLinkResult,
    TranscriptEvent,
    Understanding,
)


class InvalidModelOutput(ValueError):
    """The model answered, but not in the required form. Not retried: output is constrained
    to the schema, so this is rare, and a second call would only add dead air."""


class STTAdapter(Protocol):
    """Transcribe an async stream of mono, 16-bit signed PCM audio frames.

    An interim event is revisionable; an `is_final` event represents one complete caller
    utterance, not merely one internally finalized STT segment.
    """

    def stream_transcripts(
        self,
        audio_chunks: AsyncIterable[bytes],
        *,
        call_id: UUID,
        utterance_id: UUID,
        language: Language | None = None,
    ) -> AsyncIterator[TranscriptEvent]: ...


class LLMAdapter(Protocol):
    async def decide(self, context: AgentContext) -> Decision: ...

    async def interpret(self, context: AgentContext) -> Understanding:
        """Read what the caller meant in context.current_transcript (no reply text)."""
        ...

    async def ask(
        self, context: AgentContext, what: Ask, *, just_said: str, day: str | None = None
    ) -> str:
        """Ask the caller for `what`, in the model's own words, right after `just_said`.

        Empty when asking would be out of place now; only PAYMENT_DAY may be left out."""
        ...


class TTSAdapter(Protocol):
    def stream_audio(self, text: str, *, language: str) -> AsyncIterator[bytes]: ...


class BorrowerRepository(Protocol):
    async def get_by_id(self, borrower_id: str) -> BorrowerRecord | None: ...


class CallRepository(Protocol):
    async def start_call(
        self,
        *,
        call_id: UUID,
        borrower_id: str,
        started_at: datetime,
        language: Language,
        provider: str | None = None,
        model: str | None = None,
        prompt_version: str | None = None,
    ) -> None: ...

    async def save_outcome(
        self, outcome: OutcomeRecord, final_event: CallEvent | None = None
    ) -> None: ...


class PaymentLinkTool(Protocol):
    async def create_payment_link(self, request: PaymentLinkRequest) -> PaymentLinkResult: ...


class HandoffAdapter(Protocol):
    async def enqueue(self, request: HandoffRequest) -> HandoffResult: ...

    async def accept(self, handoff_id: UUID, *, agent_id: str) -> HandoffResult: ...

    async def cancel(self, handoff_id: UUID) -> HandoffResult: ...

    async def list_open(self) -> list[dict[str, object]]: ...

    async def complete(self, handoff_id: UUID, *, agent_id: str) -> HandoffResult: ...
