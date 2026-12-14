"""Typed runtime and persistence contracts shared across agent components."""

from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Language(StrEnum):
    EN_IN = "en-IN"
    HI_IN = "hi-IN"


class CallPhase(StrEnum):
    OPENING = "opening"
    VERIFYING = "verifying"
    VERIFIED = "verified"
    INTENT = "intent"
    TOOL_PENDING = "tool_pending"
    HANDOFF_QUEUED = "handoff_queued"
    HUMAN_CONNECTED = "human_connected"
    CLOSING = "closing"
    CLOSED = "closed"


class VerificationStatus(StrEnum):
    PENDING = "pending"
    PASS = "pass"
    FAIL = "fail"


class FactSource(StrEnum):
    BORROWER_RECORD = "borrower_record"
    BORROWER = "borrower"
    TOOL = "tool"


class Intent(StrEnum):
    PROMISE_TO_PAY = "promise_to_pay"
    CALLBACK_REQUESTED = "callback_requested"
    PAYMENT_LINK_REQUESTED = "payment_link_requested"
    HARDSHIP = "hardship"
    # A discount, fee waiver, lower EMI or restructuring: only the team can decide.
    CONCESSION_REQUEST = "concession_request"
    DISPUTE = "dispute"
    NOT_MY_LOAN = "not_my_loan"
    REQUEST_HUMAN = "request_human"
    STOP = "stop"
    ALREADY_PAID = "already_paid"
    REFUSE_TO_PAY = "refuse_to_pay"
    WRONG_NUMBER = "wrong_number"
    THIRD_PARTY = "third_party"
    # What the caller did in this turn, as opposed to a goal for the account.
    CONFIRM_IDENTITY = "confirm_identity"
    VERIFIER = "verifier"
    QUESTION = "question"
    LANGUAGE_REQUEST = "language_request"
    AFFIRM = "affirm"
    DECLINE = "decline"
    UNCLEAR = "unclear"
    OTHER = "other"


class CallOutcome(StrEnum):
    PROMISE_TO_PAY = "promise_to_pay"
    CALLBACK_REQUESTED = "callback_requested"
    PAYMENT_LINK_SENT = "payment_link_sent"
    ESCALATED = "escalated"
    DISPUTE = "dispute"
    NOT_MY_LOAN = "not_my_loan"
    STOP_REQUESTED = "stop_requested"
    ALREADY_PAID = "already_paid"
    REFUSED_TO_PAY = "refused_to_pay"
    WRONG_NUMBER = "wrong_number"
    THIRD_PARTY = "third_party"
    VERIFICATION_DECLINED = "verification_declined"
    INFORMATION_UNCLEAR = "information_unclear"
    TECHNICAL_FAILURE = "technical_failure"
    COMPLETED = "completed"


class EndReason(StrEnum):
    BORROWER_ENDED = "borrower_ended"
    AGENT_CLOSED = "agent_closed"
    HANDOFF = "handoff"
    SILENCE = "silence"
    DISCONNECT = "disconnect"
    PROVIDER_ERROR = "provider_error"


class PaymentLinkStatus(StrEnum):
    NOT_REQUESTED = "not_requested"
    PENDING = "pending"
    SENT = "sent"
    FAILED = "failed"


class HandoffStatus(StrEnum):
    NOT_REQUESTED = "not_requested"
    QUEUED = "queued"
    ACCEPTED = "accepted"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    TIMED_OUT = "timed_out"


class TranscriptEvent(Contract):
    call_id: UUID
    utterance_id: UUID
    revision: int = Field(default=0, ge=0)
    is_final: bool = False
    text: str = ""
    alternatives: list[str] = Field(default_factory=list)
    confidence: float | None = Field(default=None, ge=0, le=1)
    word_confidences: dict[str, float] = Field(default_factory=dict)
    language: Language | None = None
    started_at: datetime | None = None
    ended_at: datetime | None = None
    segment_final: bool = False
    provider_event_type: str | None = None
    provider_metadata: dict[str, Any] = Field(default_factory=dict)
    speech_started: bool = False
    speech_final: bool = False
    utterance_end: bool = False
    boundary_fallback: bool = False

    @field_validator("word_confidences")
    @classmethod
    def validate_word_confidences(cls, values: dict[str, float]) -> dict[str, float]:
        if any(score < 0 or score > 1 for score in values.values()):
            raise ValueError("word confidence values must be between 0 and 1")
        return values


class FactValue(Contract):
    value: Any
    source: FactSource
    confidence: float | None = Field(default=None, ge=0, le=1)
    confirmed: bool = False
    canonical: bool = False
    observed_at: datetime


class Turn(Contract):
    role: Literal["borrower", "agent"]
    text: str
    language: Language
    occurred_at: datetime
    transcript_event_id: UUID | None = None


class Understanding(Contract):
    """What the caller meant in one turn, read by the model before any reply is written."""

    intent: Intent
    verifier_value: str | None = None
    promise_date: date | None = None
    callback_at: datetime | None = None
    # Only when the call waits on a yes/no answer (a read-back or link consent): did the
    # caller answer it? Kept apart from intent, which names the topic ("send it" is about the
    # link, and is also a yes).
    answer: Literal["yes", "no", "neither"] | None = None
    # The caller asked whether they are talking to a person, a bot or an AI. The application
    # then states that it is automated itself, so honesty never depends on the reply wording.
    asks_if_automated: bool = False
    # Opening turn only: who is speaking, as the model reads it. Kept apart from intent because
    # the 8B model confused "the borrower is busy" with "someone says the borrower is busy".
    speaker: Literal["contact", "someone_else", "unclear"] | None = None
    # Opening turn only: the caller says the borrower has died. The call then ends with
    # condolences and goes to a person, instead of "we'll get in touch with them directly".
    contact_died: bool = False
    # The caller is saying goodbye or ending the call. Said twice without settling anything,
    # the call ends politely instead of asking the same question a third time.
    says_goodbye: bool = False
    # One plain sentence on what the caller means and how they seem ("busy and annoyed, not
    # refusing"). Written before the labels so the model describes before it classifies, and
    # given to the reply step so the reply answers the person, not only a label.
    summary: str | None = Field(default=None, max_length=400)


class AgentContext(Contract):
    """Conversation context; includes caller speech but excludes stored verifier and borrower record."""

    call_id: UUID
    phase: CallPhase
    verified: bool
    language: Language
    contact_name: str | None = None
    verification_method: Literal["last4", "dob"] = "last4"
    # Checks of the verifier made so far in this call (the call allows two).
    verification_attempts: int = 0
    safe_facts: dict[str, FactValue] = Field(default_factory=dict)
    recent_turns: list[Turn] = Field(default_factory=list, max_length=20)
    current_transcript: str
    # Call day in Asia/Kolkata, so the model can resolve relative dates.
    today_date: date | None = None
    # True when agent_said ends with a yes/no question the call is waiting on.
    awaiting_answer: bool = False
    # That question as it was first asked, for when our last reply did not repeat it.
    open_question: str | None = None
    # The intent that question is about (a promise, a callback, the payment link).
    awaiting_topic: Intent | None = None
    # Set for the first reply after verification, the one that tells the amount and due date.
    tell_account_facts: bool = False
    # What the caller said and meant in recent turns, oldest first (caller_said, summary,
    # intent): context for the reply, never a turn to reply to.
    earlier_turns: list[dict[str, str]] = Field(default_factory=list)
    # What is true in the call right now, for the reply: what the application has just asked
    # and is waiting for, and what has (not) been done yet.
    call_now: list[str] = Field(default_factory=list)
    # What the call waits for a clear yes to ("a callback on ..."), when the reply should ask
    # for it once more if the caller did not answer clearly.
    to_confirm: str | None = None
    # Running summary of the turns before recent_turns; None while the call is short.
    summary_so_far: str | None = None


class Ask(StrEnum):
    """What the call needs to find out next about paying or calling back. The application says
    which; the model asks it in its own words."""

    PAYMENT_DAY = "payment_day"
    PAY_BY_DUE_DATE = "pay_by_due_date"
    PROMISED_DAY = "promised_day"
    CORRECT_DAY = "correct_day"
    UNCLEAR_DAY = "unclear_day"
    PAST_DAY = "past_day"
    LATER_DAY = "later_day"
    DAY_WITHOUT_LINK = "day_without_link"
    CALLBACK = "callback"
    CALLBACK_TIME = "callback_time"
    CALLBACK_UNCLEAR = "callback_unclear"
    CALLBACK_PAST = "callback_past"


class Decision(Contract):
    response_text: str = Field(min_length=1, max_length=1200)
    intent: Intent = Intent.UNCLEAR
    promise_date: date | None = None
    callback_at: datetime | None = None
    identity_confirmed: bool = False
    verification_value: str | None = Field(
        default=None,
        description=(
            "Canonical extracted value: four digits for last4 or YYYY-MM-DD for dob. "
            "Null when no clear verifier value was submitted."
        ),
    )


class BorrowerRecord(Contract):
    borrower_id: str
    fictional_name: str
    verification_type: Literal["dob", "last4"]
    # Excluded from repr and model serialization to prevent accidental prompt/log exposure.
    verification_value: SecretStr = Field(repr=False, exclude=True)
    loan_type: str
    emi_amount_paise: int = Field(gt=0)
    due_date: date
    days_overdue: int = Field(ge=0)
    preferred_language: Language


class CallSessionState(Contract):
    call_id: UUID
    borrower_id: str
    borrower: BorrowerRecord = Field(exclude=True)
    phase: CallPhase = CallPhase.OPENING
    verification: VerificationStatus = VerificationStatus.PENDING
    verification_attempts: int = Field(default=0, ge=0, le=2)
    language: Language
    facts: dict[str, FactValue] = Field(default_factory=dict)
    intent: Intent | None = None
    promise_date: date | None = None
    promise_date_confirmed: bool = False
    callback_at: datetime | None = None
    awaiting_confirmation: (
        Literal["promise_date", "callback_date", "payment_link_consent"] | None
    ) = None
    pending_date_candidate: date | None = None
    pending_callback_candidate: datetime | None = None
    unrecognized_turns: int = Field(default=0, ge=0)
    refusals: int = Field(default=0, ge=0)
    goodbyes: int = Field(default=0, ge=0)
    # The read-back (date or callback time) already repeated once after an unclear answer.
    repeated_readback: date | datetime | str | None = None
    verification_declines: int = Field(default=0, ge=0)
    # What the agent's last turn asked about paying or calling back, if anything.
    last_ask: str | None = None
    payment_link_status: PaymentLinkStatus = PaymentLinkStatus.NOT_REQUESTED
    handoff_id: UUID | None = None
    recent_turns: list[Turn] = Field(default_factory=list, max_length=20)
    started_at: datetime
    ended_at: datetime | None = None

    @model_validator(mode="after")
    def borrower_identity_matches(self) -> CallSessionState:
        if self.borrower.borrower_id != self.borrower_id:
            raise ValueError("borrower snapshot must match borrower_id")
        return self


class OutcomeRecord(Contract):
    call_id: UUID
    borrower_id: str
    verified: bool
    outcome: CallOutcome
    promise_to_pay_date: date | None = None
    callback_requested: bool = False
    callback_at: datetime | None = None
    payment_link_sent: bool = False
    payment_link_status: PaymentLinkStatus = PaymentLinkStatus.NOT_REQUESTED
    escalate_to_human: bool = False
    escalation_reason: str | None = None
    language: Language
    handoff_id: UUID | None = None
    call_ended_by: EndReason
    notes: str = Field(default="", max_length=500)
    turn_count: int = Field(default=0, ge=0)
    started_at: datetime
    ended_at: datetime
    eval_run_id: UUID | None = None


class TurnMetric(Contract):
    call_id: UUID
    turn_index: int = Field(ge=0)
    stt_ms: float | None = Field(default=None, ge=0)
    # Final transcript -> first word of the reply.
    llm_ttft_ms: float | None = Field(default=None, ge=0)
    # Reply request sent -> first token received.
    llm_request_ttft_ms: float | None = Field(default=None, ge=0)
    llm_total_ms: float | None = Field(default=None, ge=0)
    tool_ms: float | None = Field(default=None, ge=0)
    tts_first_audio_ms: float | None = Field(default=None, ge=0)
    first_playback_ms: float | None = Field(default=None, ge=0)
    end_to_end_ms: float | None = Field(default=None, ge=0)
    interrupted: bool = False
    provider_error: str | None = None


class CallEvent(Contract):
    event_id: UUID
    call_id: UUID
    sequence: int = Field(ge=0)
    occurred_at: datetime
    event_type: str = Field(min_length=1, max_length=80)
    payload: dict[str, Any] = Field(default_factory=dict)
    critical: bool = False


class AgentReply(Contract):
    response_text: str = Field(min_length=1, max_length=1200)
    phase: CallPhase
    closed: bool = False
    outcome: CallOutcome | None = None
    persistence_pending: bool = False


class PaymentLinkRequest(Contract):
    call_id: UUID
    borrower_id: str
    idempotency_key: str
    consent_confirmed: bool


class PaymentLinkResult(Contract):
    succeeded: bool
    status: PaymentLinkStatus
    link_reference: str | None = None
    safe_message: str


class HandoffRequest(Contract):
    handoff_id: UUID
    call_id: UUID
    reason: str
    safe_summary: str = Field(
        max_length=500,
        description="Non-sensitive summary only; never include raw transcript or verifier data.",
    )
    language: Language
    created_at: datetime


class HandoffResult(Contract):
    handoff_id: UUID
    status: HandoffStatus
    accepted_by: str | None = None
