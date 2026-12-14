"""Async SQLAlchemy repositories; no repository is called for each voice token."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import TypeAdapter
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import async_sessionmaker

from ..domain import (
    BorrowerRecord,
    CallEvent,
    Language,
    OutcomeRecord,
    PaymentLinkStatus,
    TurnMetric,
)
from .models import (
    BorrowerRow,
    CallEventRow,
    CallRow,
    EvalCaseRunRow,
    EvalRunRow,
    TurnMetricRow,
)
from .outbox import redact_event, redact_payload

_JSON_ADAPTER = TypeAdapter(Any)


def _json_ready(value: Any) -> Any:
    return _JSON_ADAPTER.dump_python(redact_payload(value), mode="json")


class SqlBorrowerRepository:
    def __init__(self, sessions: async_sessionmaker) -> None:
        self._sessions = sessions

    async def get_by_id(self, borrower_id: str) -> BorrowerRecord | None:
        async with self._sessions() as session:
            row = await session.get(BorrowerRow, borrower_id)
            if row is None:
                return None
            return BorrowerRecord(
                borrower_id=row.borrower_id,
                fictional_name=row.fictional_name,
                verification_type=row.verification_type,
                verification_value=row.verification_value,
                loan_type=row.loan_type,
                emi_amount_paise=row.emi_amount_paise,
                due_date=row.due_date,
                days_overdue=row.days_overdue,
                preferred_language=Language(row.preferred_language),
            )


class SqlCallRepository:
    def __init__(self, sessions: async_sessionmaker) -> None:
        self._sessions = sessions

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
        values = {
            "call_id": call_id,
            "borrower_id": borrower_id,
            "started_at": started_at,
            "language": language.value,
            "provider": provider,
            "model": model,
            "prompt_version": prompt_version,
            "verified": False,
            "payment_link_status": PaymentLinkStatus.NOT_REQUESTED.value,
            "notes": "",
            "turn_count": 0,
        }
        async with self._sessions() as session, session.begin():
            await session.execute(
                insert(CallRow)
                .values(**values)
                .on_conflict_do_nothing(index_elements=[CallRow.call_id])
            )
            existing = await session.get(CallRow, call_id)
            if existing is None or existing.borrower_id != borrower_id:
                raise ValueError("call_id is already associated with a different borrower")

    async def save_outcome(
        self, outcome: OutcomeRecord, final_event: CallEvent | None = None
    ) -> None:
        if final_event is not None and final_event.call_id != outcome.call_id:
            raise ValueError("final event call_id must match outcome call_id")
        values = {
            "call_id": outcome.call_id,
            "borrower_id": outcome.borrower_id,
            "started_at": outcome.started_at,
            "ended_at": outcome.ended_at,
            "verified": outcome.verified,
            "language": outcome.language.value,
            "outcome": outcome.outcome.value,
            "promise_to_pay_date": outcome.promise_to_pay_date,
            "callback_requested": outcome.callback_requested,
            "callback_at": outcome.callback_at,
            "payment_link_sent": outcome.payment_link_sent,
            "payment_link_status": outcome.payment_link_status.value,
            "escalate_to_human": outcome.escalate_to_human,
            "escalation_reason": outcome.escalation_reason,
            "handoff_id": outcome.handoff_id,
            "call_ended_by": outcome.call_ended_by.value,
            "notes": outcome.notes,
            "turn_count": outcome.turn_count,
            "eval_run_id": outcome.eval_run_id,
        }
        mutable_values = {
            key: value for key, value in values.items() if key not in {"call_id", "borrower_id"}
        }
        async with self._sessions() as session, session.begin():
            existing = await session.get(CallRow, outcome.call_id)
            if existing is not None and existing.borrower_id != outcome.borrower_id:
                raise ValueError("outcome borrower_id does not match the call record")
            statement = insert(CallRow).values(**values)
            await session.execute(
                statement.on_conflict_do_update(
                    index_elements=[CallRow.call_id], set_=mutable_values
                )
            )
            if final_event is not None:
                final_event = redact_event(final_event)
                await session.execute(
                    insert(CallEventRow)
                    .values(
                        event_id=final_event.event_id,
                        call_id=final_event.call_id,
                        sequence=final_event.sequence,
                        occurred_at=final_event.occurred_at,
                        event_type=final_event.event_type,
                        payload=_json_ready(final_event.payload),
                    )
                    .on_conflict_do_nothing()
                )


class SqlEventRepository:
    def __init__(self, sessions: async_sessionmaker) -> None:
        self._sessions = sessions

    async def append_events(self, events: Sequence[CallEvent]) -> None:
        if not events:
            return
        values = [
            {
                "event_id": event.event_id,
                "call_id": event.call_id,
                "sequence": event.sequence,
                "occurred_at": event.occurred_at,
                "event_type": event.event_type,
                "payload": _json_ready(event.payload),
            }
            for event in (redact_event(event) for event in events)
        ]
        async with self._sessions() as session, session.begin():
            await session.execute(insert(CallEventRow).values(values).on_conflict_do_nothing())

    async def save_turn_metrics(self, metrics: Sequence[TurnMetric]) -> None:
        if not metrics:
            return
        deduplicated = {(metric.call_id, metric.turn_index): metric for metric in metrics}
        values = []
        for metric in deduplicated.values():
            values.append(
                {
                    "metric_id": _metric_id(metric.call_id, metric.turn_index),
                    "call_id": metric.call_id,
                    "turn_index": metric.turn_index,
                    "stt_ms": metric.stt_ms,
                    "llm_ttft_ms": metric.llm_ttft_ms,
                    "llm_request_ttft_ms": metric.llm_request_ttft_ms,
                    "llm_total_ms": metric.llm_total_ms,
                    "tool_ms": metric.tool_ms,
                    "tts_first_audio_ms": metric.tts_first_audio_ms,
                    "first_playback_ms": metric.first_playback_ms,
                    "end_to_end_ms": metric.end_to_end_ms,
                    "interrupted": metric.interrupted,
                    "provider_error": _json_ready(metric.provider_error),
                }
            )
        async with self._sessions() as session, session.begin():
            statement = insert(TurnMetricRow).values(values)
            await session.execute(
                statement.on_conflict_do_update(
                    index_elements=[TurnMetricRow.call_id, TurnMetricRow.turn_index],
                    set_={
                        key: getattr(statement.excluded, key)
                        for key in values[0]
                        if key not in {"metric_id", "call_id", "turn_index"}
                    },
                )
            )


class SqlEvaluationRepository:
    def __init__(self, sessions: async_sessionmaker) -> None:
        self._sessions = sessions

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
        values = {
            "eval_run_id": run_id,
            "started_at": started_at,
            "model": model,
            "provider": provider,
            "prompt_version": prompt_version,
            "seed": seed,
            "metadata_json": _json_ready(metadata),
        }
        async with self._sessions() as session, session.begin():
            await session.execute(
                insert(EvalRunRow)
                .values(**values)
                .on_conflict_do_nothing(index_elements=[EvalRunRow.eval_run_id])
            )

    async def complete_run(self, run_id: UUID, completed_at: datetime) -> None:
        from sqlalchemy import update

        async with self._sessions() as session, session.begin():
            await session.execute(
                update(EvalRunRow)
                .where(EvalRunRow.eval_run_id == run_id)
                .values(completed_at=completed_at)
            )

    async def save_case_result(self, run_id: UUID, case_id: str, result: dict[str, object]) -> None:
        values = {
            "eval_case_run_id": _eval_case_id(run_id, case_id, int(result.get("repetition", 1))),
            "eval_run_id": run_id,
            "case_id": case_id,
            "repetition": int(result.get("repetition", 1)),
            "expected": _json_ready(result.get("expected", {})),
            "actual": _json_ready(result.get("actual", {})),
            "metrics": _json_ready(result.get("metrics", {})),
            "errors": _json_ready(result.get("errors", [])),
            "passed": bool(result.get("passed", False)),
        }
        async with self._sessions() as session, session.begin():
            statement = insert(EvalCaseRunRow).values(**values)
            await session.execute(
                statement.on_conflict_do_update(
                    index_elements=[
                        EvalCaseRunRow.eval_run_id,
                        EvalCaseRunRow.case_id,
                        EvalCaseRunRow.repetition,
                    ],
                    set_={
                        key: getattr(statement.excluded, key)
                        for key in ("expected", "actual", "metrics", "errors", "passed")
                    },
                )
            )


def _metric_id(call_id: UUID, turn_index: int) -> UUID:
    from uuid import NAMESPACE_URL, uuid5

    return uuid5(NAMESPACE_URL, f"emi-agent/turn-metric/{call_id}/{turn_index}")


def _eval_case_id(run_id: UUID, case_id: str, repetition: int) -> UUID:
    from uuid import NAMESPACE_URL, uuid5

    return uuid5(NAMESPACE_URL, f"emi-agent/eval/{run_id}/{case_id}/{repetition}")
