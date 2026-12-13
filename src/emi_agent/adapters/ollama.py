"""Ollama structured-output adapter for live decisions and offline evaluation."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import date, datetime
from enum import Enum
from typing import Any
from uuid import UUID

import httpx
from pydantic import ValidationError

from ..application.spoken_numbers import hindi_number_words_to_digits
from ..domain import AgentContext, CallPhase, Decision, Intent, Understanding
from ..ports import InvalidModelOutput
from .ollama_prompts import (
    INTERPRET_ANSWER_SCHEMA,
    INTERPRET_OPENING_SCHEMA,
    INTERPRET_SCHEMA,
    INTERPRET_SYSTEM,
    REPLY_SCHEMA,
    REPLY_SYSTEM,
    verifying_reply_system,
)

PROMPT_VERSION = "emi-agent-prompt-v16"
logger = logging.getLogger(__name__)


def _json_default(value: Any) -> Any:
    """Serialize fact values (dates, datetimes, enums, UUIDs) the stdlib encoder rejects."""
    if isinstance(value, date | datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, UUID):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _clean(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _parse_date(value: Any) -> date | None:
    """An unusable model date is treated as no date; the app asks instead of guessing."""
    try:
        return date.fromisoformat(str(value)) if value else None
    except ValueError:
        return None


def _parse_datetime(value: Any) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(str(value)) if value else None
    except ValueError:
        return None
    if parsed is not None and parsed.tzinfo is None:
        return None
    return parsed


def _reply_decision(raw: str, understanding: Understanding | None) -> Decision:
    """A reply-only response becomes a Decision carrying the caller's understood meaning."""
    text = json.loads(raw)["response_text"]
    if understanding is None:
        # A lead-in written before this turn was understood carries no meaning of its own.
        return Decision(response_text=text, intent=Intent.UNCLEAR)
    return Decision(
        response_text=text,
        intent=understanding.intent,
        promise_date=understanding.promise_date,
        callback_at=understanding.callback_at,
        identity_confirmed=understanding.intent == Intent.CONFIRM_IDENTITY,
        verification_value=understanding.verifier_value,
    )


MAX_VERIFICATION_ATTEMPTS = 2


def _verification_status(context: AgentContext) -> str:
    """Where identity verification stands, so the reply never infers it from the talk."""
    if context.verified:
        return "passed"
    if context.verification_attempts >= MAX_VERIFICATION_ATTEMPTS:
        return "exhausted"
    if context.verification_attempts:
        return "failed_once"
    if context.phase == CallPhase.OPENING:
        return "not_started"
    return "pending"


class _JSONTextFieldStreamer:
    """Incrementally decode the first JSON string field, `response_text`."""

    _MARKER = '"response_text"'
    _ESCAPES = {
        '"': '"',
        "\\": "\\",
        "/": "/",
        "b": "\b",
        "f": "\f",
        "n": "\n",
        "r": "\r",
        "t": "\t",
    }

    def __init__(self, callback: Callable[[str], Awaitable[None]]) -> None:
        self._callback = callback
        self._raw = ""
        self._cursor = 0
        self._in_value = False
        self._escaped = False
        self._unicode_escape = ""
        self._finished = False
        self.emitted = False

    async def feed(self, chunk: str) -> None:
        self._raw += chunk
        if not self._in_value:
            marker = self._raw.find(self._MARKER)
            if marker < 0:
                return
            colon = self._raw.find(":", marker + len(self._MARKER))
            if colon < 0:
                return
            quote = colon + 1
            while quote < len(self._raw) and self._raw[quote].isspace():
                quote += 1
            if quote >= len(self._raw):
                return
            if self._raw[quote] != '"':
                return
            self._cursor = quote + 1
            self._in_value = True

        decoded: list[str] = []
        while self._cursor < len(self._raw) and not self._finished:
            char = self._raw[self._cursor]
            self._cursor += 1
            if self._unicode_escape:
                self._unicode_escape += char
                if len(self._unicode_escape) == 5:
                    try:
                        decoded.append(chr(int(self._unicode_escape[1:], 16)))
                    except ValueError:
                        pass
                    self._unicode_escape = ""
                continue
            if self._escaped:
                self._escaped = False
                if char == "u":
                    self._unicode_escape = "u"
                else:
                    decoded.append(self._ESCAPES.get(char, char))
                continue
            if char == "\\":
                self._escaped = True
            elif char == '"':
                self._finished = True
            else:
                decoded.append(char)
        if decoded:
            self.emitted = True
            await self._callback("".join(decoded))

    async def finish(self) -> None:
        if not self._finished:
            return


class OllamaAdapter:
    """Async Ollama chat adapter. Output is constrained to a JSON schema; a malformed
    response raises InvalidModelOutput instead of costing a second call."""

    provider = "ollama"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout_seconds: float = 12.0,
        temperature: float = 0.0,
        keep_alive: str = "30m",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.keep_alive = keep_alive
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self.last_metrics: dict[str, float | int | None] = {}
        # perf_counter() when the first word of a reply arrived; the caller clears it per turn.
        self.reply_first_token_at: float | None = None
        self.metrics_history: list[dict[str, float | int | None]] = []
        self.calls = 0

    async def decide(self, context: AgentContext) -> Decision:
        return await self._decide(context)

    async def warm_up(self) -> None:
        """Load the model into GPU memory before the first caller turn needs it: a cold load
        took about 6 s on the first reply. A request with no prompt only loads the model."""
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
                await client.post(
                    f"{self.base_url}/api/generate",
                    json={"model": self.model, "keep_alive": self.keep_alive},
                )
        except httpx.HTTPError as exc:
            logger.warning("llm_warm_up_failed error=%s", type(exc).__name__)

    async def interpret(self, context: AgentContext) -> Understanding:
        """Understand the caller's turn: intent, verifier value, dates. No reply text.

        Closing the call because someone else is on the line cannot be undone, so while
        verifying, that label gets a second look: the opening question, "who is speaking?",
        about the same words. ("No. How do I know you're from Lumen Finance?" was read as a
        wrong number after the caller had confirmed their name.)
        """
        understanding = await self._interpret(context, self._interpret_payload(context))
        if context.phase == CallPhase.VERIFYING and understanding.intent in {
            Intent.WRONG_NUMBER,
            Intent.THIRD_PARTY,
        }:
            payload = self._interpret_payload(context) | {"phase": "opening"}
            second = await self._interpret(
                context.model_copy(update={"phase": CallPhase.OPENING}), payload
            )
            if second.speaker == "someone_else":
                return understanding.model_copy(
                    update={"speaker": second.speaker, "contact_died": second.contact_died}
                )
            return second
        return understanding

    async def _interpret(self, context: AgentContext, payload: dict[str, Any]) -> Understanding:
        if context.awaiting_answer:
            schema = INTERPRET_ANSWER_SCHEMA
        elif context.phase == CallPhase.OPENING:
            schema = INTERPRET_OPENING_SCHEMA
        else:
            schema = INTERPRET_SCHEMA
        raw, metrics = await self._request(
            payload, schema, system_prompt=INTERPRET_SYSTEM, num_predict=160
        )
        metrics["step"] = "interpret"
        self.metrics_history.append(metrics)
        try:
            data = json.loads(raw)
            understanding = Understanding(
                intent=Intent(data["intent"]),
                verifier_value=_clean(data.get("verifier_value")),
                promise_date=_parse_date(data.get("promise_date")),
                callback_at=_parse_datetime(data.get("callback_at")),
                answer=data.get("answer") if context.awaiting_answer else None,
                asks_if_automated=data.get("asks_if_automated") is True,
                contact_died=(
                    context.phase == CallPhase.OPENING and data.get("contact_died") is True
                ),
                says_goodbye=data.get("says_goodbye") is True,
                speaker=data.get("speaker") if context.phase == CallPhase.OPENING else None,
                summary=(_clean(data.get("summary")) or "")[:400] or None,
            )
        except (KeyError, ValueError, TypeError, ValidationError) as exc:
            raise InvalidModelOutput("Ollama returned an invalid understanding") from exc
        logger.info(
            "llm_understanding call_id=%s phase=%s intent=%s answer=%s verifier_given=%s "
            "promise_date=%s callback_at=%s",
            context.call_id,
            context.phase.value,
            understanding.intent.value,
            understanding.answer,
            understanding.verifier_value is not None,
            understanding.promise_date,
            understanding.callback_at,
        )
        return understanding

    @staticmethod
    def _interpret_payload(context: AgentContext) -> dict[str, Any]:
        phase = {
            CallPhase.OPENING: "opening",
            CallPhase.VERIFYING: "verifying",
        }.get(context.phase, "verified")
        turns = list(context.recent_turns)
        agent_said = next((t.text for t in reversed(turns) if t.role == "agent"), None)
        recent = [f"{'agent' if t.role == 'agent' else 'caller'}: {t.text}" for t in turns[-5:-1]]
        due = context.safe_facts.get("due_date")
        caller = context.current_transcript
        payload: dict[str, Any] = {
            "phase": phase,
            "contact_name": context.contact_name,
            "verification_method": context.verification_method,
            "today_date": (
                f"{context.today_date.isoformat()} ({context.today_date:%A})"
                if context.today_date
                else None
            ),
            "due_date": due.value if due is not None and context.verified else None,
            "recent": recent,
            "agent_said": agent_said,
            "caller_said": caller,
        }
        if context.awaiting_answer:
            payload["awaiting_answer"] = True
        numerals = hindi_number_words_to_digits(caller)
        if numerals != caller:
            payload["caller_said_numerals"] = numerals
        return payload

    async def decide_streaming(
        self,
        context: AgentContext,
        on_response_chunk: Callable[[str], Awaitable[None]],
    ) -> Decision:
        """Stream response_text as it is generated, then return the validated full decision."""
        return await self._decide(context, on_response_chunk=on_response_chunk)

    async def _decide(
        self,
        context: AgentContext,
        *,
        on_response_chunk: Callable[[str], Awaitable[None]] | None = None,
    ) -> Decision:
        if context.understanding is None and not context.lead_in:
            raise ValueError("a reply needs the caller's understood meaning")
        self.calls += 1
        payload = self._reply_payload(context)
        text_streamer = None
        if on_response_chunk is not None:

            async def forward(text: str) -> None:
                if self.reply_first_token_at is None:
                    self.reply_first_token_at = time.perf_counter()
                await on_response_chunk(text)

            text_streamer = _JSONTextFieldStreamer(forward)
        system_prompt = REPLY_SYSTEM
        if context.lead_in and context.phase == CallPhase.VERIFYING:
            system_prompt = verifying_reply_system(
                context.contact_name or "the account holder", context.verification_method
            )
            payload = {
                "language": context.language.value,
                "conversation": payload["conversation"],
                # What the caller meant on the turns before this one; this turn is still being
                # understood in the background.
                "earlier_turns": context.earlier_turns,
                "caller_said": context.current_transcript,
            }
            if context.summary_so_far:
                payload["summary_so_far"] = context.summary_so_far
        raw, metrics = await self._request(
            payload,
            REPLY_SCHEMA,
            system_prompt=system_prompt,
            on_content_chunk=text_streamer.feed if text_streamer else None,
        )
        if text_streamer:
            await text_streamer.finish()
        metrics["step"] = "reply"
        self.last_metrics = metrics
        self.metrics_history.append(metrics)
        try:
            return _reply_decision(raw, context.understanding)
        except (ValidationError, ValueError, KeyError, TypeError) as exc:
            raise InvalidModelOutput("Ollama returned an invalid reply") from exc

    @staticmethod
    def _reply_payload(context: AgentContext) -> dict[str, Any]:
        """What Priya needs to decide how to continue: the conversation, what the caller
        meant, the state of the call, the facts she may use, and what the app does next."""
        understanding = context.understanding
        hints = context.spoken_hints
        payload: dict[str, Any] = {
            "language": context.language.value,
            "conversation": [
                {"role": turn.role, "text": turn.text} for turn in context.recent_turns
            ],
            "caller_said": context.current_transcript,
            "call_state": {
                "stage": context.phase.value,
                "verified": context.verified,
                "verification": {
                    "status": _verification_status(context),
                    "attempts": context.verification_attempts,
                    "max_attempts": MAX_VERIFICATION_ATTEMPTS,
                },
                "contact_name": context.contact_name,
                "verifier_needed": context.verification_method,
            },
            "permitted_facts": {
                key: fact.value
                for key, fact in context.safe_facts.items()
                if key in {"emi_amount_spoken", "due_date_spoken", "emi_status", "loan_type"}
            },
            # Everything the application is doing around this reply, in one place.
            "application": {
                "says_next": context.app_question,
                "ending_call": context.call_ending,
                "what_happens_next": hints.get("what_happens_next"),
                "tell_account_facts": hints.get("tell_account_facts") == "true",
                "already_said_this_turn": hints.get("already_said_this_turn"),
                "avoid_repeating": context.avoid_repeating,
            },
        }
        if context.summary_so_far:
            payload["summary_so_far"] = context.summary_so_far
        if understanding is not None:
            payload["caller_meant"] = {
                "summary": understanding.summary,
                "intent": understanding.intent.value,
            }
        if context.lead_in:
            # Written while this turn is still being understood: what the caller meant last
            # turn, and the application speaks next (it may ask, read back, check or close).
            if context.earlier_turns:
                payload["earlier_turns"] = context.earlier_turns
            payload["application"] = {
                "speaks_after_you": True,
                "already_said_this_turn": hints.get("already_said_this_turn"),
                "avoid_repeating": context.avoid_repeating,
            }
        return payload

    @staticmethod
    async def _consume(
        response: httpx.Response,
        chunks: list[str],
        on_content_chunk: Callable[[str], Awaitable[None]] | None,
        holder: dict[str, Any],
    ) -> None:
        async for line in response.aiter_lines():
            if not line:
                continue
            item = json.loads(line)
            content = item.get("message", {}).get("content", "")
            if content:
                holder.setdefault("first_chunk", time.perf_counter())
                chunks.append(content)
                if on_content_chunk is not None:
                    await on_content_chunk(content)
            if item.get("done"):
                holder["final"] = item

    async def _request(
        self,
        user_payload: dict[str, Any],
        schema: dict[str, Any],
        *,
        system_prompt: str,
        on_content_chunk: Callable[[str], Awaitable[None]] | None = None,
        num_predict: int = 256,
    ) -> tuple[str, dict[str, float | int | None]]:
        request_data = {
            "model": self.model,
            "stream": True,
            "format": schema,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature,
                "num_ctx": 4096,
                "num_predict": num_predict,
            },
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": json.dumps(user_payload, ensure_ascii=False, default=_json_default),
                },
            ],
        }
        started = time.perf_counter()
        chunks: list[str] = []
        final_holder: dict[str, Any] = {}
        timeout = httpx.Timeout(self.timeout_seconds)
        async with httpx.AsyncClient(timeout=timeout) as client:
            for attempt in (1, 2):
                async with client.stream(
                    "POST", f"{self.base_url}/api/chat", json=request_data
                ) as response:
                    if response.status_code >= 500 and attempt == 1:
                        # The status arrives before any content, so a retry cannot repeat
                        # speech. Ollama occasionally fails a request it serves fine again.
                        body = (await response.aread()).decode("utf-8", "replace")
                        logger.warning(
                            "ollama_server_error status=%s body=%s",
                            response.status_code,
                            body[:300],
                        )
                        continue
                    response.raise_for_status()
                    await self._consume(response, chunks, on_content_chunk, final_holder)
                    break
        final = final_holder.get("final", {})
        first_chunk = final_holder.get("first_chunk")
        elapsed = time.perf_counter() - started
        if not chunks:
            raise ValueError("Ollama returned an empty response")
        metrics: dict[str, float | int | None] = {
            "ttft_ms": round((first_chunk - started) * 1000, 1) if first_chunk else None,
            "total_ms": round(elapsed * 1000, 1),
            "prompt_tokens": final.get("prompt_eval_count"),
            "prompt_eval_ms": round(final.get("prompt_eval_duration", 0) / 1_000_000, 1),
            "generation_tokens": final.get("eval_count"),
            "generation_ms": round(final.get("eval_duration", 0) / 1_000_000, 1),
        }
        return "".join(chunks), metrics
