"""SQLAlchemy 2.x schema. Verifier values are excluded from dashboard grants."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class BorrowerRow(Base):
    __tablename__ = "borrowers"
    __table_args__ = (
        CheckConstraint(
            "verification_type IN ('dob', 'last4')", name="ck_borrowers_verification_type"
        ),
        CheckConstraint("emi_amount_paise > 0", name="ck_borrowers_emi_positive"),
        CheckConstraint("days_overdue >= 0", name="ck_borrowers_days_overdue_nonnegative"),
        CheckConstraint("preferred_language IN ('en-IN', 'hi-IN')", name="ck_borrowers_language"),
    )

    borrower_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    fictional_name: Mapped[str] = mapped_column(String(120), nullable=False)
    verification_type: Mapped[str] = mapped_column(String(8), nullable=False)
    verification_value: Mapped[str] = mapped_column(String(32), nullable=False)
    loan_type: Mapped[str] = mapped_column(String(40), nullable=False)
    emi_amount_paise: Mapped[int] = mapped_column(Integer, nullable=False)
    due_date: Mapped[date] = mapped_column(Date, nullable=False)
    days_overdue: Mapped[int] = mapped_column(Integer, nullable=False)
    preferred_language: Mapped[str] = mapped_column(String(8), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class CallRow(Base):
    __tablename__ = "calls"

    call_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True)
    borrower_id: Mapped[str] = mapped_column(ForeignKey("borrowers.borrower_id"), nullable=False)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    language: Mapped[str] = mapped_column(String(8), nullable=False)
    outcome: Mapped[str | None] = mapped_column(String(40))
    promise_to_pay_date: Mapped[date | None] = mapped_column(Date)
    callback_requested: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    callback_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    payment_link_sent: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    payment_link_status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="not_requested"
    )
    escalate_to_human: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    escalation_reason: Mapped[str | None] = mapped_column(String(120))
    handoff_id: Mapped[UUID | None] = mapped_column(PGUUID(as_uuid=True))
    call_ended_by: Mapped[str | None] = mapped_column(String(24))
    notes: Mapped[str] = mapped_column(String(500), nullable=False, default="")
    turn_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    eval_run_id: Mapped[UUID | None] = mapped_column(PGUUID(as_uuid=True))
    provider: Mapped[str | None] = mapped_column(String(32))
    model: Mapped[str | None] = mapped_column(String(120))
    prompt_version: Mapped[str | None] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class CallEventRow(Base):
    __tablename__ = "call_events"
    __table_args__ = (
        UniqueConstraint("call_id", "sequence", name="uq_call_events_call_sequence"),
        Index("ix_call_events_call_time", "call_id", "occurred_at"),
    )

    event_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True)
    call_id: Mapped[UUID] = mapped_column(
        ForeignKey("calls.call_id", ondelete="CASCADE"), nullable=False
    )
    sequence: Mapped[int] = mapped_column(Integer, nullable=False)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    event_type: Mapped[str] = mapped_column(String(80), nullable=False)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)


class TurnMetricRow(Base):
    __tablename__ = "turn_metrics"
    __table_args__ = (UniqueConstraint("call_id", "turn_index", name="uq_turn_metrics_call_turn"),)

    metric_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True)
    call_id: Mapped[UUID] = mapped_column(
        ForeignKey("calls.call_id", ondelete="CASCADE"), nullable=False
    )
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    stt_ms: Mapped[float | None] = mapped_column(Float)
    llm_ttft_ms: Mapped[float | None] = mapped_column(Float)
    llm_request_ttft_ms: Mapped[float | None] = mapped_column(Float)
    llm_total_ms: Mapped[float | None] = mapped_column(Float)
    tool_ms: Mapped[float | None] = mapped_column(Float)
    tts_first_audio_ms: Mapped[float | None] = mapped_column(Float)
    first_playback_ms: Mapped[float | None] = mapped_column(Float)
    end_to_end_ms: Mapped[float | None] = mapped_column(Float)
    interrupted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    provider_error: Mapped[str | None] = mapped_column(String(160))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class EvalRunRow(Base):
    __tablename__ = "eval_runs"

    eval_run_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    model: Mapped[str] = mapped_column(String(120), nullable=False)
    provider: Mapped[str] = mapped_column(String(32), nullable=False)
    prompt_version: Mapped[str] = mapped_column(String(80), nullable=False)
    seed: Mapped[int | None] = mapped_column(Integer)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)


class EvalCaseRunRow(Base):
    __tablename__ = "eval_case_runs"
    __table_args__ = (
        UniqueConstraint("eval_run_id", "case_id", "repetition", name="uq_eval_case_repetition"),
    )

    eval_case_run_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True)
    eval_run_id: Mapped[UUID] = mapped_column(
        ForeignKey("eval_runs.eval_run_id", ondelete="CASCADE"), nullable=False
    )
    case_id: Mapped[str] = mapped_column(String(100), nullable=False)
    repetition: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    expected: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    actual: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict)
    errors: Mapped[list[Any]] = mapped_column(JSONB, nullable=False, default=list)
    passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class HandoffRequestRow(Base):
    __tablename__ = "handoff_requests"
    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'accepted', 'completed', 'cancelled', 'timed_out')",
            name="ck_handoff_status",
        ),
        Index(
            "uq_handoff_open_call",
            "call_id",
            unique=True,
            postgresql_where=text("status IN ('queued', 'accepted')"),
        ),
    )

    handoff_id: Mapped[UUID] = mapped_column(PGUUID(as_uuid=True), primary_key=True)
    call_id: Mapped[UUID] = mapped_column(
        ForeignKey("calls.call_id", ondelete="CASCADE"), nullable=False
    )
    status: Mapped[str] = mapped_column(String(16), nullable=False)
    reason: Mapped[str] = mapped_column(String(120), nullable=False)
    safe_summary: Mapped[str] = mapped_column(String(500), nullable=False)
    language: Mapped[str] = mapped_column(String(8), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    accepted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    accepted_by: Mapped[str | None] = mapped_column(String(120))
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
