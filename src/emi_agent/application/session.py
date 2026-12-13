"""Per-call in-memory state owner; turn operations intentionally have no DB port."""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from ..domain import (
    CallPhase,
    CallSessionState,
    FactValue,
    Language,
    Turn,
)
from ..ports import BorrowerRepository, CallRepository


class BorrowerNotFoundError(LookupError):
    pass


class ActiveCallSession:
    """Owns the already-loaded borrower snapshot and mutable session state."""

    def __init__(self, state: CallSessionState) -> None:
        self.state = state
        self.turn_count = 0

    def record_turn(self, turn: Turn) -> None:
        self.state.recent_turns.append(turn)
        del self.state.recent_turns[:-20]
        self.turn_count += 1

    def set_fact(self, name: str, fact: FactValue) -> None:
        self.state.facts[name] = fact

    def transition(self, phase: CallPhase) -> None:
        self.state.phase = phase

    def next_response_generation(self) -> int:
        self.state.response_generation_id += 1
        return self.state.response_generation_id


async def open_call_session(
    borrower_repository: BorrowerRepository,
    call_repository: CallRepository,
    *,
    borrower_id: str,
    call_id: UUID,
    started_at: datetime,
    language: Language | None = None,
    provider: str | None = None,
    model: str | None = None,
    prompt_version: str | None = None,
) -> ActiveCallSession:
    """Fetch borrower once, record call opening, then return DB-free call state."""
    borrower = await borrower_repository.get_by_id(borrower_id)
    if borrower is None:
        raise BorrowerNotFoundError(borrower_id)
    call_language = language or borrower.preferred_language
    await call_repository.start_call(
        call_id=call_id,
        borrower_id=borrower.borrower_id,
        started_at=started_at,
        language=call_language,
        provider=provider,
        model=model,
        prompt_version=prompt_version,
    )
    return ActiveCallSession(
        CallSessionState(
            call_id=call_id,
            borrower_id=borrower.borrower_id,
            borrower=borrower,
            language=call_language,
            started_at=started_at,
        )
    )
