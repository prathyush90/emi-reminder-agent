"""PostgreSQL-backed handoff queue with atomic single-agent acceptance."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import async_sessionmaker

from ..domain import HandoffRequest, HandoffResult, HandoffStatus
from .models import HandoffRequestRow
from .outbox import redact_payload


class SqlHandoffAdapter:
    def __init__(self, sessions: async_sessionmaker) -> None:
        self._sessions = sessions

    async def enqueue(self, request: HandoffRequest) -> HandoffResult:
        safe_summary = redact_payload({"summary": request.safe_summary}).get("summary", "")
        values = {
            "handoff_id": request.handoff_id,
            "call_id": request.call_id,
            "status": HandoffStatus.QUEUED.value,
            "reason": request.reason,
            "safe_summary": safe_summary,
            "language": request.language.value,
            "created_at": request.created_at,
        }
        try:
            async with self._sessions() as session, session.begin():
                current = await session.scalar(
                    select(HandoffRequestRow)
                    .where(
                        HandoffRequestRow.call_id == request.call_id,
                        HandoffRequestRow.status.in_(
                            [HandoffStatus.QUEUED.value, HandoffStatus.ACCEPTED.value]
                        ),
                    )
                    .with_for_update()
                )
                if current is not None:
                    return HandoffResult(
                        handoff_id=current.handoff_id,
                        status=HandoffStatus(current.status),
                        accepted_by=current.accepted_by,
                    )
                await session.execute(
                    insert(HandoffRequestRow)
                    .values(**values)
                    .on_conflict_do_nothing(index_elements=[HandoffRequestRow.handoff_id])
                )
                current = await session.get(HandoffRequestRow, request.handoff_id)
                if current is None:
                    raise RuntimeError("handoff enqueue did not create a queue row")
                return HandoffResult(
                    handoff_id=current.handoff_id,
                    status=HandoffStatus(current.status),
                    accepted_by=current.accepted_by,
                )
        except IntegrityError:
            # The partial unique index is the final arbiter if simultaneous enqueues race.
            async with self._sessions() as session:
                current = await session.scalar(
                    select(HandoffRequestRow).where(
                        HandoffRequestRow.call_id == request.call_id,
                        HandoffRequestRow.status.in_(
                            [HandoffStatus.QUEUED.value, HandoffStatus.ACCEPTED.value]
                        ),
                    )
                )
                if current is None:
                    raise
                return HandoffResult(
                    handoff_id=current.handoff_id,
                    status=HandoffStatus(current.status),
                    accepted_by=current.accepted_by,
                )

    async def accept(self, handoff_id: UUID, *, agent_id: str) -> HandoffResult:
        async with self._sessions() as session, session.begin():
            accepted = await session.scalar(
                update(HandoffRequestRow)
                .where(
                    HandoffRequestRow.handoff_id == handoff_id,
                    HandoffRequestRow.status == HandoffStatus.QUEUED.value,
                )
                .values(
                    status=HandoffStatus.ACCEPTED.value,
                    accepted_at=datetime.now(UTC),
                    accepted_by=agent_id,
                )
                .returning(HandoffRequestRow)
            )
            if accepted is not None:
                return HandoffResult(
                    handoff_id=accepted.handoff_id,
                    status=HandoffStatus.ACCEPTED,
                    accepted_by=accepted.accepted_by,
                )
            current = await session.get(HandoffRequestRow, handoff_id)
            if current is None:
                raise KeyError(f"unknown handoff {handoff_id}")
            return HandoffResult(
                handoff_id=current.handoff_id,
                status=HandoffStatus(current.status),
                accepted_by=current.accepted_by,
            )

    async def list_open(self) -> list[dict[str, object]]:
        """Return queued and accepted handoffs, excluding borrower/verifier records."""
        async with self._sessions() as session:
            rows = await session.scalars(
                select(HandoffRequestRow)
                .where(
                    HandoffRequestRow.status.in_(
                        [HandoffStatus.QUEUED.value, HandoffStatus.ACCEPTED.value]
                    )
                )
                .order_by(HandoffRequestRow.created_at)
                .limit(100)
            )
            return [
                {
                    "handoff_id": str(row.handoff_id),
                    "call_id": str(row.call_id),
                    "status": row.status,
                    "reason": row.reason,
                    "safe_summary": row.safe_summary,
                    "language": row.language,
                    "created_at": row.created_at.isoformat(),
                    "accepted_by": row.accepted_by,
                }
                for row in rows
            ]

    async def complete(self, handoff_id: UUID, *, agent_id: str) -> HandoffResult:
        async with self._sessions() as session, session.begin():
            row = await session.scalar(
                update(HandoffRequestRow)
                .where(
                    HandoffRequestRow.handoff_id == handoff_id,
                    HandoffRequestRow.status == HandoffStatus.ACCEPTED.value,
                    HandoffRequestRow.accepted_by == agent_id,
                )
                .values(status=HandoffStatus.COMPLETED.value, closed_at=datetime.now(UTC))
                .returning(HandoffRequestRow)
            )
            if row is None:
                current = await session.get(HandoffRequestRow, handoff_id)
                if current is None:
                    raise KeyError(f"unknown handoff {handoff_id}")
                return HandoffResult(
                    handoff_id=current.handoff_id,
                    status=HandoffStatus(current.status),
                    accepted_by=current.accepted_by,
                )
            return HandoffResult(
                handoff_id=row.handoff_id,
                status=HandoffStatus.COMPLETED,
                accepted_by=row.accepted_by,
            )

    async def cancel(self, handoff_id: UUID) -> HandoffResult:
        async with self._sessions() as session, session.begin():
            cancelled = await session.scalar(
                update(HandoffRequestRow)
                .where(
                    HandoffRequestRow.handoff_id == handoff_id,
                    HandoffRequestRow.status == HandoffStatus.QUEUED.value,
                )
                .values(status=HandoffStatus.CANCELLED.value, closed_at=datetime.now(UTC))
                .returning(HandoffRequestRow)
            )
            current = cancelled or await session.get(HandoffRequestRow, handoff_id)
            if current is None:
                raise KeyError(f"unknown handoff {handoff_id}")
            return HandoffResult(
                handoff_id=current.handoff_id,
                status=HandoffStatus(current.status),
                accepted_by=current.accepted_by,
            )
