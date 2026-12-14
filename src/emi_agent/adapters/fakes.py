"""Deterministic fake providers and in-memory repositories for contract work."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterable, AsyncIterator, Awaitable, Callable, Sequence
from datetime import datetime
from uuid import UUID

from ..application.policy import classify_yes_no
from ..domain import (
    AgentContext,
    Ask,
    BorrowerRecord,
    CallEvent,
    CallPhase,
    Decision,
    HandoffRequest,
    HandoffResult,
    HandoffStatus,
    Intent,
    Language,
    OutcomeRecord,
    PaymentLinkRequest,
    PaymentLinkResult,
    PaymentLinkStatus,
    TranscriptEvent,
    Understanding,
)


class FakeSTTAdapter:
    def __init__(self, events: Sequence[TranscriptEvent] = ()) -> None:
        self._events = tuple(events)

    def stream_transcripts(
        self,
        audio_chunks: AsyncIterable[bytes],
        *,
        call_id: UUID,
        utterance_id: UUID,
        language: str | None = None,
    ) -> AsyncIterator[TranscriptEvent]:
        del audio_chunks, call_id, utterance_id, language

        async def _events() -> AsyncIterator[TranscriptEvent]:
            for event in self._events:
                yield event

        return _events()


class FakeLLMAdapter:
    """Scripted model. Each scripted Decision stands for one caller turn: interpret() reads
    the caller's meaning from it and the following decide() returns its reply."""

    def __init__(
        self,
        decisions: Sequence[Decision] = (),
        answers: Sequence[str] = (),
        automated_questions: Sequence[int] = (),
        speakers: Sequence[str] = (),
        questions: Sequence[str] = (),
    ) -> None:
        self._decisions = list(decisions)
        # Scripted yes/no answers, used in order on turns that wait for one.
        self._answers = list(answers)
        # interpret() call numbers (1-based) on which the caller asks whether this is a bot.
        self._automated_questions = set(automated_questions)
        # Scripted "who is speaking" readings, used in order on opening turns.
        self._speakers = list(speakers)
        # Scripted questions about paying or a callback; without them a marker names the topic.
        self._questions = list(questions)
        self.asked: list[tuple[Ask, str, str | None]] = []
        self._interpreted: Decision | None = None
        self.calls = 0
        self.interpret_calls = 0
        self.contexts: list[AgentContext] = []
        self.interpret_contexts: list[AgentContext] = []

    def _next(self) -> Decision:
        if self._decisions:
            return self._decisions.pop(0)
        return Decision(
            intent="unclear",
            response_text="Could you please repeat that?",
        )

    async def interpret(self, context: AgentContext) -> Understanding:
        self.interpret_calls += 1
        self.interpret_contexts.append(context)
        plain = classify_yes_no(context.current_transcript)
        if (
            context.awaiting_answer
            and len(context.current_transcript.split()) <= 4
            and (plain is not None)
        ):
            # A bare "yes" or "no" needs no script: any model reads it right.
            decision = Decision(
                response_text="Okay.", intent=Intent.AFFIRM if plain else Intent.DECLINE
            )
        else:
            decision = self._next()
        self._interpreted = decision
        intent = decision.intent
        if decision.verification_value is not None:
            intent = Intent.VERIFIER
        elif context.phase == CallPhase.OPENING and decision.identity_confirmed:
            intent = Intent.CONFIRM_IDENTITY
        answer = None
        if context.awaiting_answer and self._answers:
            answer = self._answers.pop(0)
        return Understanding(
            intent=intent,
            verifier_value=decision.verification_value,
            promise_date=decision.promise_date,
            callback_at=decision.callback_at,
            answer=answer,
            asks_if_automated=self.interpret_calls in self._automated_questions,
            speaker=(
                self._speakers.pop(0)
                if self._speakers
                and (
                    context.phase == CallPhase.OPENING
                    or intent in {Intent.WRONG_NUMBER, Intent.THIRD_PARTY}
                )
                else None
            ),
        )

    async def decide(self, context: AgentContext) -> Decision:
        if self._interpreted is None and not context.tell_account_facts:
            await asyncio.sleep(0)  # interpret() runs beside this; let it read the turn first
        self.calls += 1
        self.contexts.append(context)
        interpreted, self._interpreted = self._interpreted, None
        # A caller turn's reply is the decision interpret() read for it; the disclosure after a
        # passed check is a scripted decision of its own.
        if interpreted is not None and not context.tell_account_facts:
            return interpreted
        return self._next()

    async def ask(
        self, context: AgentContext, what: Ask, *, just_said: str, day: str | None = None
    ) -> str:
        self.asked.append((what, just_said, day))
        if self._questions:
            return self._questions.pop(0)
        return f"[{what.value}{f' {day}' if day else ''}]?"

    async def decide_streaming(
        self,
        context: AgentContext,
        on_response_chunk: Callable[[str], Awaitable[None]],
    ) -> Decision:
        decision = await self.decide(context)
        await on_response_chunk(decision.response_text)
        return decision


class FakeTTSAdapter:
    def stream_audio(self, text: str, *, language: str) -> AsyncIterator[bytes]:
        del language

        async def _audio() -> AsyncIterator[bytes]:
            # Text bytes stand in for a chunk; this is not playable audio.
            yield text.encode("utf-8")

        return _audio()

    def stream_audio_chunks(
        self,
        text_chunks: AsyncIterable[str],
        *,
        language: str,
    ) -> AsyncIterator[bytes]:
        del language

        async def _audio() -> AsyncIterator[bytes]:
            async for text in text_chunks:
                if text:
                    yield text.encode("utf-8")

        return _audio()


class FakeBorrowerRepository:
    def __init__(self, borrowers: Sequence[BorrowerRecord] = ()) -> None:
        self._borrowers = {borrower.borrower_id: borrower for borrower in borrowers}

    async def get_by_id(self, borrower_id: str) -> BorrowerRecord | None:
        return self._borrowers.get(borrower_id)


class FakeCallRepository:
    def __init__(self) -> None:
        self.started_calls: dict[UUID, dict[str, object]] = {}
        self.outcomes: dict[UUID, OutcomeRecord] = {}
        self.final_events: dict[UUID, CallEvent] = {}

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
    ) -> None:
        existing = self.started_calls.get(call_id)
        if existing is not None and existing["borrower_id"] != borrower_id:
            raise ValueError("call_id is already associated with a different borrower")
        self.started_calls.setdefault(
            call_id,
            {
                "borrower_id": borrower_id,
                "started_at": started_at,
                "language": language,
                "provider": provider,
                "model": model,
                "prompt_version": prompt_version,
            },
        )

    async def save_outcome(
        self, outcome: OutcomeRecord, final_event: CallEvent | None = None
    ) -> None:
        self.outcomes[outcome.call_id] = outcome
        if final_event is not None:
            self.final_events.setdefault(final_event.event_id, final_event)


class FakeEvaluationRepository:
    def __init__(self) -> None:
        self.case_results: list[tuple[UUID, str, dict[str, object]]] = []
        self.runs: dict[UUID, dict[str, object]] = {}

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
    ) -> None:
        self.runs.setdefault(
            run_id,
            {
                "started_at": started_at,
                "model": model,
                "provider": provider,
                "prompt_version": prompt_version,
                "seed": seed,
                "metadata": metadata,
                "completed_at": None,
            },
        )

    async def complete_run(self, run_id: UUID, completed_at: datetime) -> None:
        self.runs[run_id]["completed_at"] = completed_at

    async def save_case_result(self, run_id: UUID, case_id: str, result: dict[str, object]) -> None:
        self.case_results.append((run_id, case_id, result))


class FakePaymentLinkTool:
    def __init__(self, *, delay_seconds: float = 0.0) -> None:
        self.results: dict[str, PaymentLinkResult] = {}
        self.calls = 0
        # Simulated service latency, so the demo shows what the caller hears meanwhile.
        self.delay_seconds = delay_seconds

    async def create_payment_link(self, request: PaymentLinkRequest) -> PaymentLinkResult:
        existing = self.results.get(request.idempotency_key)
        if existing is not None:
            return existing
        self.calls += 1
        if self.delay_seconds > 0:
            await asyncio.sleep(self.delay_seconds)
        if not request.consent_confirmed:
            result = PaymentLinkResult(
                succeeded=False,
                status=PaymentLinkStatus.FAILED,
                safe_message="I need your confirmation before sending a payment link.",
            )
        else:
            result = PaymentLinkResult(
                succeeded=True,
                status=PaymentLinkStatus.SENT,
                link_reference=f"fake-link-{request.idempotency_key}",
                safe_message="Your payment link has been sent.",
            )
        self.results[request.idempotency_key] = result
        return result


class FakeHandoffAdapter:
    def __init__(self) -> None:
        self.requests: dict[UUID, HandoffRequest] = {}
        self.statuses: dict[UUID, HandoffStatus] = {}
        self.accepted_by: dict[UUID, str] = {}

    async def enqueue(self, request: HandoffRequest) -> HandoffResult:
        for handoff_id, existing in self.requests.items():
            if existing.call_id == request.call_id and self.statuses[handoff_id] in {
                HandoffStatus.QUEUED,
                HandoffStatus.ACCEPTED,
            }:
                return HandoffResult(
                    handoff_id=handoff_id,
                    status=self.statuses[handoff_id],
                    accepted_by=self.accepted_by.get(handoff_id),
                )
        self.requests.setdefault(request.handoff_id, request)
        self.statuses.setdefault(request.handoff_id, HandoffStatus.QUEUED)
        return HandoffResult(
            handoff_id=request.handoff_id, status=self.statuses[request.handoff_id]
        )

    async def accept(self, handoff_id: UUID, *, agent_id: str) -> HandoffResult:
        if handoff_id not in self.requests:
            raise KeyError(f"unknown handoff {handoff_id}")
        status = self.statuses[handoff_id]
        if status == HandoffStatus.QUEUED:
            self.statuses[handoff_id] = HandoffStatus.ACCEPTED
            self.accepted_by[handoff_id] = agent_id
        return HandoffResult(
            handoff_id=handoff_id,
            status=self.statuses[handoff_id],
            accepted_by=self.accepted_by.get(handoff_id),
        )

    async def cancel(self, handoff_id: UUID) -> HandoffResult:
        if handoff_id not in self.requests:
            raise KeyError(f"unknown handoff {handoff_id}")
        if self.statuses[handoff_id] == HandoffStatus.QUEUED:
            self.statuses[handoff_id] = HandoffStatus.CANCELLED
        return HandoffResult(
            handoff_id=handoff_id,
            status=self.statuses[handoff_id],
            accepted_by=self.accepted_by.get(handoff_id),
        )

    async def list_open(self) -> list[dict[str, object]]:
        return [
            {
                "handoff_id": str(handoff_id),
                "call_id": str(request.call_id),
                "status": self.statuses[handoff_id].value,
                "reason": request.reason,
                "safe_summary": request.safe_summary,
                "language": request.language.value,
                "created_at": request.created_at.isoformat(),
                "accepted_by": self.accepted_by.get(handoff_id),
            }
            for handoff_id, request in self.requests.items()
            if self.statuses[handoff_id] in {HandoffStatus.QUEUED, HandoffStatus.ACCEPTED}
        ]

    async def complete(self, handoff_id: UUID, *, agent_id: str) -> HandoffResult:
        if handoff_id not in self.requests:
            raise KeyError(f"unknown handoff {handoff_id}")
        if (
            self.statuses[handoff_id] == HandoffStatus.ACCEPTED
            and self.accepted_by.get(handoff_id) == agent_id
        ):
            self.statuses[handoff_id] = HandoffStatus.COMPLETED
        return HandoffResult(
            handoff_id=handoff_id,
            status=self.statuses[handoff_id],
            accepted_by=self.accepted_by.get(handoff_id),
        )
