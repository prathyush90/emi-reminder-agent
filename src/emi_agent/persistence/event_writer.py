"""Outcome writing that survives a database failure: what cannot be saved goes to the outbox."""

from __future__ import annotations

from uuid import NAMESPACE_URL, uuid5

from sqlalchemy.exc import SQLAlchemyError

from ..domain import CallEvent, OutcomeRecord
from ..ports import CallRepository
from .outbox import JsonlOutbox, outbox_record, redact_event


async def persist_outcome_or_outbox(
    call_repository: CallRepository,
    outbox: JsonlOutbox,
    outcome: OutcomeRecord,
    final_event: CallEvent | None = None,
) -> bool:
    """Return True only after Postgres committed; outbox means sync is pending."""
    try:
        await call_repository.save_outcome(
            outcome, redact_event(final_event) if final_event else None
        )
        return True
    except (SQLAlchemyError, ConnectionError, TimeoutError, OSError):
        payload = {
            "outcome": outcome.model_dump(mode="json"),
            "final_event": redact_event(final_event).model_dump(mode="json")
            if final_event
            else None,
        }
        await outbox.append(outbox_record("outcome", _outcome_event_id(outcome), payload))
        return False


def _outcome_event_id(outcome: OutcomeRecord):
    return uuid5(NAMESPACE_URL, f"emi-agent/outbox/outcome/{outcome.call_id}")
