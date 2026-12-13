"""Redacted, append-only JSONL outbox with at-least-once idempotent replay."""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict

_DROP_KEYS = (
    "verification",
    "verifier",
    "date_of_birth",
    "dob",
    "last4",
    "audio",
    "transcript",
    "utterance_text",
    "raw_text",
    "api_key",
    "authorization",
    "password",
    "secret",
    "access_token",
    "notes",
)
_DROP_EXACT_KEYS = {"text", "content", "message", "utterance", "transcript_text", "raw_transcript"}
_SAFE_EVENT_FIELDS = {
    "borrower_id",
    "phase",
    "intent",
    "action",
    "status",
    "reason_code",
    "policy_code",
    "result_code",
    "language",
    "provider",
    "model",
    "turn_count",
    "turn_index",
    "confidence",
    "duration_ms",
    "interrupted",
    "redacted",
}
_LONG_NUMBER = re.compile(r"(?<!\d)(?:\+?\d[\s().-]*){10,19}(?!\d)")
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~-]+")
_VERIFIER_TEXT = re.compile(
    r"(?i)\b(?:date\s+of\s+birth|dob|last\s*(?:four|4)(?:\s+digits)?|verifier)"
    r"\s*(?:is|are|:|=)?\s*[A-Za-z0-9-]+"
)
_UUID_TEXT = re.compile(
    r"(?i)^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)


class OutboxRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: UUID
    record_type: Literal["call_event", "turn_metric", "outcome"]
    occurred_at: datetime
    payload: dict[str, Any]


def redact_payload(value: Any) -> Any:
    """Drop known sensitive fields recursively and mask bearer/phone-like strings."""
    if isinstance(value, dict):
        clean: dict[str, Any] = {}
        for key, item in value.items():
            normalized = key.casefold().replace("-", "_")
            if normalized in _DROP_EXACT_KEYS or any(
                fragment in normalized for fragment in _DROP_KEYS
            ):
                continue
            clean[key] = redact_payload(item)
        return clean
    if isinstance(value, list):
        return [redact_payload(item) for item in value]
    if isinstance(value, str):
        if _UUID_TEXT.fullmatch(value):
            return value
        scrubbed = _BEARER.sub("Bearer [REDACTED]", value)
        scrubbed = _VERIFIER_TEXT.sub("[REDACTED_VERIFIER]", scrubbed)
        return _LONG_NUMBER.sub("[REDACTED_NUMBER]", scrubbed)
    if hasattr(value, "model_dump"):
        return redact_payload(value.model_dump(mode="json"))
    return value


def redact_event(event):  # noqa: ANN001 - returns a copy of the validated CallEvent
    payload = {
        key: redact_payload(value)
        for key, value in event.payload.items()
        if key in _SAFE_EVENT_FIELDS and isinstance(value, (str, int, float, bool, type(None)))
    }
    if "verification" in event.event_type.casefold():
        payload = {"redacted": True}
    return event.model_copy(update={"payload": payload})


class JsonlOutbox:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.done_path = path.with_suffix(path.suffix + ".done")
        self._lock = asyncio.Lock()

    async def append(self, record: OutboxRecord) -> None:
        payload = redact_payload(record.model_dump(mode="json"))
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n"
        async with self._lock:
            await asyncio.to_thread(self._append_fsync, self.path, line)

    async def replay_pending(
        self,
        handler: Callable[[OutboxRecord], Awaitable[None]],
    ) -> tuple[int, int]:
        """Replay unmarked records; a crash after DB commit is safe to retry."""
        async with self._lock:
            lines = await asyncio.to_thread(self._read_lines, self.path)
            done_ids = set(await asyncio.to_thread(self._read_lines, self.done_path))
            replayed = failed = 0
            for line in lines:
                record = OutboxRecord.model_validate_json(line)
                if str(record.event_id) in done_ids:
                    continue
                try:
                    await handler(record)
                except Exception:
                    failed += 1
                    continue
                await asyncio.to_thread(
                    self._append_fsync,
                    self.done_path,
                    str(record.event_id) + "\n",
                )
                done_ids.add(str(record.event_id))
                replayed += 1
            return replayed, failed

    @staticmethod
    def _append_fsync(path: Path, line: str) -> None:
        import os

        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        descriptor = os.open(path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "a", encoding="utf-8") as stream:
            stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def _read_lines(path: Path) -> list[str]:
        if not path.exists():
            return []
        return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def outbox_record(record_type: str, event_id: UUID, payload: Any) -> OutboxRecord:
    return OutboxRecord(
        event_id=event_id,
        record_type=record_type,  # type: ignore[arg-type]
        occurred_at=datetime.now(UTC),
        payload=redact_payload(
            payload.model_dump(mode="json") if hasattr(payload, "model_dump") else payload
        ),
    )
