"""Bounded, non-blocking hot-path event/metric queue and redacted outbox."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Sequence
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy.exc import SQLAlchemyError

from ..domain import CallEvent, OutcomeRecord, TurnMetric
from ..ports import CallRepository, EventRepository
from .outbox import JsonlOutbox, OutboxRecord, outbox_record, redact_event


class AsyncEventWriter:
    def __init__(
        self,
        event_repository: EventRepository,
        outbox: JsonlOutbox,
        *,
        event_capacity: int = 256,
        metric_capacity: int = 512,
        coalesced_metric_capacity: int = 256,
        batch_size: int = 50,
        flush_interval_s: float = 0.1,
    ) -> None:
        if min(event_capacity, metric_capacity, coalesced_metric_capacity, batch_size) < 1:
            raise ValueError("queue capacities and batch size must be positive")
        self._event_repository = event_repository
        self._outbox = outbox
        self._events: asyncio.Queue[CallEvent] = asyncio.Queue(maxsize=event_capacity)
        self._metrics: asyncio.Queue[TurnMetric] = asyncio.Queue(maxsize=metric_capacity)
        self._coalesced: OrderedDict[tuple[object, int], TurnMetric] = OrderedDict()
        self._coalesced_capacity = coalesced_metric_capacity
        self._batch_size = batch_size
        self._flush_interval_s = flush_interval_s
        self._wake = asyncio.Event()
        self._stop = False
        self._task: asyncio.Task[None] | None = None
        self._overflow_tasks: set[asyncio.Task[None]] = set()
        self._overflow_write_failures = 0
        self.dropped_metrics = 0
        self.outboxed_critical_events = 0
        self.persistence_warnings = 0

    def start(self) -> None:
        if self._task is not None and not self._task.done():
            return
        self._stop = False
        self._task = asyncio.create_task(self._run(), name="redacted-event-writer")

    async def publish_event(self, event: CallEvent) -> bool:
        if self._task is None:
            self.start()
        safe_event = redact_event(event)
        try:
            self._events.put_nowait(safe_event)
            self._wake.set()
            return True
        except asyncio.QueueFull:
            if not event.critical:
                self.persistence_warnings += 1
                return False
            task = asyncio.create_task(
                self._outbox.append(outbox_record("call_event", event.event_id, safe_event)),
                name="critical-event-outbox-write",
            )
            self._overflow_tasks.add(task)
            task.add_done_callback(self._finish_overflow_write)
            self.outboxed_critical_events += 1
            return True

    def publish_metric(self, metric: TurnMetric) -> None:
        if self._task is None:
            self.start()
        try:
            self._metrics.put_nowait(metric)
        except asyncio.QueueFull:
            key = (metric.call_id, metric.turn_index)
            self._coalesced[key] = metric
            self._coalesced.move_to_end(key)
            while len(self._coalesced) > self._coalesced_capacity:
                self._coalesced.popitem(last=False)
                self.dropped_metrics += 1
            self.persistence_warnings += 1
        self._wake.set()

    async def close(self) -> None:
        if self._task is None:
            return
        self._stop = True
        self._wake.set()
        await self._task
        self._task = None
        while self._overflow_tasks:
            await asyncio.gather(*tuple(self._overflow_tasks), return_exceptions=True)
        if self._overflow_write_failures:
            raise RuntimeError("critical event outbox write failed")

    async def _run(self) -> None:
        while True:
            if self._events.empty() and self._metrics.empty() and not self._coalesced:
                if self._stop:
                    return
                self._wake.clear()
                try:
                    await asyncio.wait_for(self._wake.wait(), timeout=self._flush_interval_s)
                except TimeoutError:
                    pass
            events = self._drain(self._events, self._batch_size)
            metric_slots = max(0, self._batch_size - len(events))
            metrics = self._drain(self._metrics, metric_slots)
            while self._coalesced and len(events) + len(metrics) < self._batch_size:
                _, metric = self._coalesced.popitem(last=False)
                metrics.append(metric)
            if events or metrics:
                await self._persist_batch(events, metrics)

    @staticmethod
    def _drain(queue: asyncio.Queue, count: int) -> list:
        items = []
        for _ in range(count):
            try:
                items.append(queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return items

    async def _persist_batch(
        self, events: Sequence[CallEvent], metrics: Sequence[TurnMetric]
    ) -> None:
        try:
            await self._event_repository.append_events(events)
            await self._event_repository.save_turn_metrics(metrics)
        except (SQLAlchemyError, ConnectionError, TimeoutError, OSError):
            self.persistence_warnings += 1
            for event in events:
                await self._outbox.append(outbox_record("call_event", event.event_id, event))
            for metric in metrics:
                await self._outbox.append(
                    outbox_record("turn_metric", _metric_event_id(metric), metric)
                )

    def _finish_overflow_write(self, task: asyncio.Task[None]) -> None:
        self._overflow_tasks.discard(task)
        if task.cancelled() or task.exception() is not None:
            self._overflow_write_failures += 1
            self.persistence_warnings += 1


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


async def replay_outbox(
    outbox: JsonlOutbox,
    *,
    event_repository: EventRepository,
    call_repository: CallRepository,
) -> tuple[int, int]:
    async def apply(record: OutboxRecord) -> None:
        if record.record_type == "call_event":
            await event_repository.append_events([CallEvent.model_validate(record.payload)])
        elif record.record_type == "turn_metric":
            await event_repository.save_turn_metrics([TurnMetric.model_validate(record.payload)])
        elif record.record_type == "outcome":
            outcome = OutcomeRecord.model_validate(record.payload["outcome"])
            final_event_data = record.payload.get("final_event")
            final_event = CallEvent.model_validate(final_event_data) if final_event_data else None
            await call_repository.save_outcome(outcome, final_event)

    return await outbox.replay_pending(apply)


def _metric_event_id(metric: TurnMetric):
    return uuid5(NAMESPACE_URL, f"emi-agent/outbox/metric/{metric.call_id}/{metric.turn_index}")


def _outcome_event_id(outcome: OutcomeRecord):
    return uuid5(NAMESPACE_URL, f"emi-agent/outbox/outcome/{outcome.call_id}")
