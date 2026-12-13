"""Provider and persistence interfaces; implementations stay replaceable."""

from __future__ import annotations

from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Protocol
from uuid import UUID

from .domain import (
    AgentContext,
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
    TurnMetric,
    Understanding,
)


class InvalidModelOutput(ValueError):
    """The model answered, but not in the required form. Not retried: output is constrained
    to the schema, so this is rare, and a second call would only add dead air."""


if TYPE_CHECKING:
    from .evaluation.judge import JudgeTrace, ToneJudgment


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


class StreamingLLMAdapter(LLMAdapter, Protocol):
    async def decide_streaming(
        self,
        context: AgentContext,
        on_response_chunk: Callable[[str], Awaitable[None]],
    ) -> Decision: ...


class ToneJudge(Protocol):
    async def score(self, trace: JudgeTrace) -> ToneJudgment: ...


class TTSAdapter(Protocol):
    def stream_audio(self, text: str, *, language: str) -> AsyncIterator[bytes]: ...


class StreamingTTSAdapter(TTSAdapter, Protocol):
    def stream_audio_chunks(
        self, text_chunks: AsyncIterable[str], *, language: str
    ) -> AsyncIterator[bytes]: ...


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


class EventRepository(Protocol):
    async def append_events(self, events: Sequence[CallEvent]) -> None: ...

    async def save_turn_metrics(self, metrics: Sequence[TurnMetric]) -> None: ...


class EvaluationRepository(Protocol):
    async def create_run(
        self,
        *,
        run_id: UUID,
        started_at: datetime,
        model: str,
        provider: str,
        prompt_version: str,
        seed: int | None,
        metadata: dict[str, object],
    ) -> None: ...

    async def complete_run(self, run_id: UUID, completed_at: datetime) -> None: ...

    async def save_case_result(
        self, run_id: UUID, case_id: str, result: dict[str, object]
    ) -> None: ...


class PaymentLinkTool(Protocol):
    async def create_payment_link(self, request: PaymentLinkRequest) -> PaymentLinkResult: ...


class HandoffAdapter(Protocol):
    async def enqueue(self, request: HandoffRequest) -> HandoffResult: ...

    async def accept(self, handoff_id: UUID, *, agent_id: str) -> HandoffResult: ...

    async def cancel(self, handoff_id: UUID) -> HandoffResult: ...

    async def list_open(self) -> list[dict[str, object]]: ...

    async def complete(self, handoff_id: UUID, *, agent_id: str) -> HandoffResult: ...
