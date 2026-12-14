"""Ollama structured-output adapter for live decisions and offline evaluation."""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Awaitable, Callable
from datetime import date, datetime
from enum import Enum
from typing import Any
from uuid import UUID

import httpx
from pydantic import ValidationError

from ..application.spoken_numbers import hindi_number_words_to_digits
from ..domain import AgentContext, Ask, CallPhase, Decision, Intent, Understanding
from ..ports import InvalidModelOutput
from .ollama_prompts import (
    ANSWER_SCHEMA,
    ANSWER_SYSTEM,
    ASK_HAS_NO_PLACE,
    CONFIRMING_REMINDER,
    CONFIRMING_SCHEMA,
    GOODBYE_SCHEMA,
    GOODBYE_SYSTEM,
    INTERPRET_ANSWER_SCHEMA,
    INTERPRET_OPENING_SCHEMA,
    INTERPRET_SCHEMA,
    INTERPRET_SYSTEM,
    REFUSAL_SCHEMA,
    REFUSAL_SYSTEM,
    REPLY_REMINDER,
    REPLY_SCHEMA,
    SPEAKER_SCHEMA,
    SPEAKER_SYSTEM,
    ask_reminder,
    ask_schema,
    ask_system,
    confirming_reply_system,
    disclosure_reply_system,
    for_verified_caller,
    opening_reply_system,
    verified_reply_system,
    verifying_reply_system,
)

PROMPT_VERSION = "emi-agent-prompt-v19"
# Room for the longest prompt plus its answer. If a call outgrows it, Ollama drops half of what
# it has read, and every later turn reads the whole prompt again (about 2 s).
CONTEXT_TOKENS = 8192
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
            await self._callback("".join(decoded))


REPLY_TEMPERATURE = 0.4
# Labels that record nothing and close nothing.
_NOT_ACTED_ON = frozenset({Intent.OTHER, Intent.AFFIRM, Intent.DECLINE, Intent.UNCLEAR})


def _last_question(context: AgentContext) -> str | None:
    """The last question the agent asked, so the next one is worded differently."""
    for turn in reversed(context.recent_turns):
        if turn.role == "agent":
            sentences = re.findall(r"[^.!?।]+[.!?।]+", turn.text)
            asked = [s.strip() for s in sentences if s.strip().endswith("?")]
            return asked[-1] if asked else None
    return None


def _agent_said(context: AgentContext) -> str | None:
    """Our last line, with the question still open after it: a "yes" two turns after the
    read-back was judged against the "Alright." in between."""
    said = next((t.text for t in reversed(context.recent_turns) if t.role == "agent"), None)
    if context.open_question and context.open_question not in (said or ""):
        return f"{said or ''} {context.open_question}".strip()
    return said


def _today(context: AgentContext) -> str:
    day = context.today_date
    return f"{day:%A} {day.day} {day:%B %Y}" if day else "not known"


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
        # Reply request sent -> its first token back: the model server's share of that wait.
        self.reply_request_ttft_ms: float | None = None
        self.metrics_history: list[dict[str, float | int | None]] = []
        self.calls = 0

    async def decide(self, context: AgentContext) -> Decision:
        return await self._decide(context)

    async def warm_up(self) -> None:
        """Load the model and read the long understanding instructions before the first caller
        turn needs them. Ollama keeps what it has read, so that turn only reads its own words.
        The context size must match the real requests, or Ollama loads the model again."""
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(120.0)) as client:
                response = await client.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": self.model,
                        "stream": False,
                        "keep_alive": self.keep_alive,
                        "options": {
                            "temperature": 0,
                            "num_ctx": CONTEXT_TOKENS,
                            "num_predict": 1,
                        },
                        "messages": [
                            {"role": "system", "content": INTERPRET_SYSTEM},
                            {"role": "user", "content": "{}"},
                        ],
                    },
                )
                response.raise_for_status()
        except httpx.HTTPError as exc:
            logger.warning("llm_warm_up_failed error=%s", type(exc).__name__)

    async def interpret(self, context: AgentContext) -> Understanding:
        """Understand the caller's turn: intent, verifier value, dates. No reply text.

        Closing the call because someone else is on the line cannot be undone, so while
        verifying, that label gets a second look: one small question, "who is speaking?",
        about the same words. ("No. How do I know you're from Lumen Finance?" was read as a
        wrong number, and "can you check my friend's account?" as a third party, after the
        caller had confirmed their name.)
        """
        understanding = await self._interpret(context, self._interpret_payload(context))
        if context.awaiting_answer and (
            understanding.answer in {"yes", "no"}
            or understanding.intent in {Intent.AFFIRM, context.awaiting_topic}
        ):
            return await self._checked_answer(context, understanding)
        if understanding.says_goodbye and understanding.intent not in _NOT_ACTED_ON:
            return await self._checked_goodbye(context, understanding)
        if understanding.intent == Intent.DECLINE and not context.verified:
            return await self._checked_refusal(context, understanding)
        if context.phase == CallPhase.VERIFYING and understanding.intent in {
            Intent.WRONG_NUMBER,
            Intent.THIRD_PARTY,
        }:
            raw, metrics = await self._request(
                {"caller_said": context.current_transcript},
                SPEAKER_SCHEMA,
                system_prompt=SPEAKER_SYSTEM.format(name=context.contact_name),
                num_predict=100,
            )
            metrics["step"] = "interpret"
            self.metrics_history.append(metrics)
            try:
                second = json.loads(raw)
                intent = Intent.WRONG_NUMBER if second["wrong_number"] else Intent.THIRD_PARTY
                someone_else = second["wrong_number"] or second["not_contact"]
                return understanding.model_copy(
                    update={
                        "intent": intent,
                        "speaker": "someone_else" if someone_else else "contact",
                        "contact_died": second["contact_died"],
                    }
                )
            except (KeyError, ValueError, TypeError) as exc:
                raise InvalidModelOutput("Ollama returned an invalid speaker") from exc
        return understanding

    async def _checked_answer(
        self, context: AgentContext, understanding: Understanding
    ) -> Understanding:
        """A yes to a read-back books it and ends the call, and a no throws it away, so garbled
        words must count as neither ("I set them to PPM already" was a yes): the answer is read
        once more, on its own."""
        asked = context.open_question or _agent_said(context) or ""
        raw, metrics = await self._request(
            {
                "today_date": context.today_date.isoformat() if context.today_date else None,
                "agent_asked": asked,
                "caller_said": context.current_transcript,
            },
            ANSWER_SCHEMA,
            system_prompt=ANSWER_SYSTEM,
            num_predict=70,
        )
        metrics["step"] = "interpret"
        self.metrics_history.append(metrics)
        try:
            read = json.loads(raw)
            answer, also_asks, garbled = read["answer"], read["also_asks"], read["garbled"]
        except (KeyError, ValueError, TypeError) as exc:
            raise InvalidModelOutput("Ollama returned an invalid answer") from exc
        if answer == "yes" and not also_asks:
            # Nothing but a yes, whatever topic the turn was labelled with.
            return understanding.model_copy(update={"answer": answer, "intent": Intent.AFFIRM})
        if answer == "neither" and understanding.answer != "neither":
            # The first reading took the words for an answer, so its one-line summary says so too;
            # later turns see the caller's own words instead.
            summary = "The words could not be made out." if garbled else None
            understanding = understanding.model_copy(update={"summary": summary})
        if answer != "neither":
            return understanding.model_copy(update={"answer": answer})
        if not garbled and understanding.intent not in {Intent.AFFIRM, context.awaiting_topic}:
            # About something else ("I'll pay today", asked about the link): that still holds.
            return understanding.model_copy(update={"answer": answer})
        return understanding.model_copy(
            update={
                "answer": answer,
                "intent": Intent.OTHER,
                "promise_date": None,
                "callback_at": None,
            }
        )

    async def _checked_goodbye(
        self, context: AgentContext, understanding: Understanding
    ) -> Understanding:
        """ "Okay, thank you, bye" was recorded as already paid: a goodbye that would be acted on
        as a request is read once more, on its own."""
        raw, metrics = await self._request(
            {"caller_said": context.current_transcript},
            GOODBYE_SCHEMA,
            system_prompt=GOODBYE_SYSTEM,
            num_predict=60,
        )
        metrics["step"] = "interpret"
        self.metrics_history.append(metrics)
        try:
            only_goodbye = json.loads(raw)["only_goodbye"]
        except (KeyError, ValueError, TypeError) as exc:
            raise InvalidModelOutput("Ollama returned an invalid goodbye check") from exc
        if not only_goodbye:
            return understanding
        return understanding.model_copy(
            update={
                "intent": Intent.OTHER,
                "promise_date": None,
                "callback_at": None,
                "summary": "The caller says goodbye.",
            }
        )

    async def _checked_refusal(
        self, context: AgentContext, understanding: Understanding
    ) -> Understanding:
        """Refusals before the identity check are counted and end the call, so one is read once
        more, on its own. A wary question is a question, and digits that were labelled a
        refusal ("It's four eight two one", after several doubts) are still checked."""
        if context.phase == CallPhase.OPENING:
            asked = f"whether they are {context.contact_name or 'the account holder'}"
        elif context.verification_method == "dob":
            asked = "their date of birth"
        else:
            asked = "the last four digits of their account number"
        raw, metrics = await self._request(
            {"asked_for": asked, "caller_said": context.current_transcript},
            REFUSAL_SCHEMA,
            system_prompt=REFUSAL_SYSTEM,
            num_predict=60,
        )
        metrics["step"] = "interpret"
        self.metrics_history.append(metrics)
        try:
            does = json.loads(raw)["does"]
        except (KeyError, ValueError, TypeError) as exc:
            raise InvalidModelOutput("Ollama returned an invalid refusal check") from exc
        if does == "refuses":
            return understanding
        if does == "gives_it" and context.phase == CallPhase.VERIFYING:
            return understanding.model_copy(update={"intent": Intent.VERIFIER})
        return understanding.model_copy(update={"intent": Intent.QUESTION, "verifier_value": None})

    async def _interpret(self, context: AgentContext, payload: dict[str, Any]) -> Understanding:
        if context.awaiting_answer:
            schema = INTERPRET_ANSWER_SCHEMA
        elif context.phase == CallPhase.OPENING:
            schema = INTERPRET_OPENING_SCHEMA
        else:
            schema = INTERPRET_SCHEMA
        if context.verified:
            schema = for_verified_caller(schema)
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
        agent_said = _agent_said(context)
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

    async def ask(
        self, context: AgentContext, what: Ask, *, just_said: str, day: str | None = None
    ) -> str:
        payload = {
            "language": context.language.value,
            "you_asked_before": _last_question(context),
            "caller_said": context.current_transcript,
            "you_just_said": just_said,
            "what_to_write": ask_reminder(what, day),
        }
        raw, metrics = await self._request(
            payload,
            ask_schema(what),
            system_prompt=ask_system(context.contact_name or "the caller", what, day),
            num_predict=120,
            temperature=REPLY_TEMPERATURE,
        )
        metrics["step"] = "ask"
        self.metrics_history.append(metrics)
        try:
            data = json.loads(raw)
            if any(data.get(key) for key in ASK_HAS_NO_PLACE):
                return ""
            return str(data["response_text"]).strip()
        except (KeyError, ValueError, TypeError) as exc:
            raise InvalidModelOutput("Ollama returned an invalid question") from exc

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
        self.calls += 1
        text_streamer = None
        if on_response_chunk is not None:

            async def forward(text: str) -> None:
                if self.reply_first_token_at is None:
                    self.reply_first_token_at = time.perf_counter()
                await on_response_chunk(text)

            text_streamer = _JSONTextFieldStreamer(forward)
        confirming = context.verified and context.to_confirm is not None
        raw, metrics = await self._request(
            self._reply_payload(context, confirming=confirming),
            CONFIRMING_SCHEMA if confirming else REPLY_SCHEMA,
            system_prompt=self._reply_prompt(context),
            on_content_chunk=text_streamer.feed if text_streamer else None,
            # With none, the same few words open every reply; figures and meaning stay exact.
            temperature=None if context.tell_account_facts else REPLY_TEMPERATURE,
        )
        metrics["step"] = "reply"
        self.last_metrics = metrics
        self.metrics_history.append(metrics)
        try:
            return Decision(response_text=json.loads(raw)["response_text"])
        except (ValidationError, ValueError, KeyError, TypeError) as exc:
            raise InvalidModelOutput("Ollama returned an invalid reply") from exc

    @staticmethod
    def _reply_prompt(context: AgentContext) -> str:
        """Each step of the call has its own prompt, with only the facts that step may use."""
        name = context.contact_name or "the account holder"
        if context.phase == CallPhase.OPENING:
            return opening_reply_system(name)
        if not context.verified:
            return verifying_reply_system(name, context.verification_method)
        facts = {key: fact.value for key, fact in context.safe_facts.items()}
        emi = (
            name,
            facts["emi_amount_spoken"],
            facts["due_date_spoken"],
            facts.get("emi_status") == "overdue",
        )
        if context.tell_account_facts:
            return disclosure_reply_system(*emi)
        if context.to_confirm is not None:
            return confirming_reply_system(*emi, context.to_confirm, _today(context))
        return verified_reply_system(*emi, context.call_now, _today(context))

    @staticmethod
    def _reply_payload(context: AgentContext, *, confirming: bool) -> dict[str, Any]:
        """The conversation so far, what the caller meant on earlier turns, and their words.
        This turn is still being understood in the background."""
        conversation = [{"role": turn.role, "text": turn.text} for turn in context.recent_turns]
        last = next((t.text for t in reversed(context.recent_turns) if t.role == "agent"), None)
        if context.tell_account_facts:
            return {"language": context.language.value, "you_last_said": last}
        payload: dict[str, Any] = {"language": context.language.value}
        if confirming:
            # Our question and their answer come last, side by side; the rest is background.
            if conversation and conversation[-1]["role"] == "agent":
                conversation = conversation[:-1]
            payload["earlier_conversation"] = conversation
            payload["earlier_turns"] = context.earlier_turns
            if context.summary_so_far:
                payload["summary_so_far"] = context.summary_so_far
            payload["we_asked"] = _agent_said(context)
            payload["caller_said"] = context.current_transcript
            payload["how_to_reply"] = CONFIRMING_REMINDER
            return payload
        payload["conversation"] = conversation
        payload["earlier_turns"] = context.earlier_turns
        payload["caller_said"] = context.current_transcript
        if context.summary_so_far:
            payload["summary_so_far"] = context.summary_so_far
        if last:
            payload["you_last_said"] = last
        payload["how_to_reply"] = REPLY_REMINDER[context.verified]
        return payload

    async def _consume(
        self,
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
                first = holder.setdefault("first_chunk", time.perf_counter())
                # Only replies are streamed to a callback.
                if on_content_chunk is not None and self.reply_request_ttft_ms is None:
                    self.reply_request_ttft_ms = (first - holder["sent"]) * 1000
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
        temperature: float | None = None,
    ) -> tuple[str, dict[str, float | int | None]]:
        request_data = {
            "model": self.model,
            "stream": True,
            "format": schema,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": self.temperature if temperature is None else temperature,
                "num_ctx": CONTEXT_TOKENS,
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
                final_holder["sent"] = time.perf_counter()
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
