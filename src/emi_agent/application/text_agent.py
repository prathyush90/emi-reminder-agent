"""Text-first safe call flow; model decisions never bypass deterministic policy."""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime, timedelta
from uuid import UUID, uuid4

from ..domain import (
    AgentContext,
    AgentReply,
    BorrowerRecord,
    CallEvent,
    CallOutcome,
    CallPhase,
    CallSessionState,
    Decision,
    EndReason,
    FactSource,
    FactValue,
    HandoffRequest,
    Intent,
    Language,
    OutcomeRecord,
    PaymentLinkRequest,
    PaymentLinkResult,
    PaymentLinkStatus,
    TranscriptEvent,
    Turn,
    Understanding,
    VerificationStatus,
)
from ..persistence.event_writer import persist_outcome_or_outbox
from ..persistence.outbox import JsonlOutbox
from ..ports import CallRepository, HandoffAdapter, InvalidModelOutput, LLMAdapter, PaymentLinkTool
from .dates import (
    IST,
    DateParseResult,
    parse_callback_datetime,
    parse_payment_date,
    parse_spoken_dob,
    parse_time,
)
from .formatters import format_inr_amount, format_spoken_date, format_spoken_datetime
from .policy import (
    classify_yes_no,
    extract_numeric_mentions,
    is_hindi_text,
    is_stop_request,
    is_unsafe_model_text,
)
from .session import ActiveCallSession
from .spoken_numbers import says_fewer_than_four_digits, spoken_four_digit_groups
from .verification import verify_borrower_value

logger = logging.getLogger(__name__)


_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
# History markers for replies the caller cut off; the prompt tells the model what they mean.
INTERRUPTED_MARKER = " [interrupted by caller]"
NOT_HEARD_MARKER = " [not heard: caller spoke before playback]"


class _RepeatedReply(Exception):
    """The model's reply opened with the same sentence as the previous agent reply."""


_SENTENCE_END = re.compile(r"[.?!।](?:\s|$)")


def _first_sentence(text: str) -> str:
    match = _SENTENCE_END.search(text)
    return text[: match.end()] if match else text


# Word separators. Python's \w excludes Devanagari vowel signs and virama, so the whole
# Devanagari block (minus the danda punctuation) counts as word characters.
_NON_WORD = re.compile(r"[^\w\u0900-\u0963\u0966-\u097f]+|_")


def _normalize(text: str) -> str:
    return _NON_WORD.sub(" ", text).strip().lower()


def _same_opening(reply: str, previous: str) -> bool:
    """True when both replies open with the same sentence (long enough to matter)."""
    first = _normalize(_first_sentence(reply))
    return len(first) >= 20 and first == _normalize(_first_sentence(previous))


class _FirstSentenceGate:
    """Holds streamed text until the first sentence is complete, then checks for a repeat.

    TTS already waits for a whole sentence before speaking, so holding it costs no latency.
    """

    def __init__(self, previous: str | None, forward: Callable[[str], Awaitable[None]]) -> None:
        self._previous = previous
        self._forward = forward
        self._buffer = ""
        self._released = previous is None

    async def feed(self, chunk: str) -> None:
        if self._released:
            await self._forward(chunk)
            return
        self._buffer += chunk
        if _SENTENCE_END.search(self._buffer):
            await self._release()

    async def finish(self) -> None:
        if not self._released:
            await self._release()

    async def _release(self) -> None:
        if self._previous is not None and _same_opening(self._buffer, self._previous):
            raise _RepeatedReply
        self._released = True
        buffered, self._buffer = self._buffer, ""
        if buffered:
            await self._forward(buffered)


_SENTENCE = re.compile(r".*?[.?!।](?:\s+|$)", re.S)
_MAYBE_DECIMAL = re.compile(r"[0-9०-९]\.$")
_FAREWELL = re.compile(
    r"\b(?:good\s?bye|bye|take care|have a (?:good|nice|great) (?:day|evening))\b|अलविदा|"
    r"शुभ दिन|ध्यान रखें",
    re.I,
)
# A disclosure must not state a payment status the records do not show.
_PAYMENT_STATUS_CLAIM = re.compile(
    r"\byou(?:'ve| have)\s+(?:already\s+)?paid\b|\b(?:was|has been|have been|is)\s+paid\b|"
    r"\b(?:in order|up to date|all clear|no dues)\b|"
    r"भुगतान (?:कर दिया|हो चुका|हो गया)",
    re.I,
)


# The disclosure tells facts only; sending anything happens later, with consent, via a tool.
_PROMISED_SENDING = re.compile(r"\b(?:send|sent|sending|link|sms|text message|email)\b|भेज", re.I)


# Requests for information are questions too ("Please let me know a time that suits you.").
_REQUEST = re.compile(
    r"\b(?:let (?:me|us) know|tell me|share (?:a|the|your)|could you|can you|would you|"
    r"i'?d like to know|i would like to know|i want to know|i need to know|"
    r"please (?:confirm|provide|give|say|share))\b|बताइए|बताएं|बताएँ|बता दीजिए",
    re.I,
)


def _is_question(sentence: str) -> bool:
    return sentence.rstrip().endswith("?") or _REQUEST.search(sentence) is not None


def _said_before(sentence: str, previous: str | None) -> bool:
    """True when a sentence of four or more words was already said, word for word, in the
    previous agent reply."""
    if not previous:
        return False
    words = _normalize(sentence)
    return len(words.split()) >= 4 and words in _normalize(previous)


def _without_questions(
    text: str,
    app_question: str | None = None,
    previous: str | None = None,
    said_this_turn: str | None = None,
    *,
    drop_questions: bool = True,
    drop_pattern: re.Pattern[str] | None = None,
    earlier_words: frozenset[str] | None = None,
) -> str:
    """Drop question sentences (unless ``drop_questions`` is false), restatements of the
    application's next question or of a line it already spoke this turn, and sentences
    already said in the previous reply."""
    sentences = [m.group(0) for m in _SENTENCE.finditer(text)]
    tail = _SENTENCE.sub("", text)
    if tail.strip():
        sentences.append(tail)
    kept = [
        sentence
        for sentence in sentences
        if not (drop_questions and _is_question(sentence))
        and not is_unsafe_model_text(sentence)
        and not _restates(sentence, app_question)
        and not _restates(sentence, said_this_turn)
        and not _said_before(sentence, previous)
        and not (drop_pattern is not None and drop_pattern.search(sentence))
        and not _repeats_earlier(sentence, earlier_words)
    ]
    return "".join(kept).strip()


def _safe_sentences(text: str, secret: re.Pattern[str]) -> str:
    """The text without sentences that threaten, shame, press, promise relief or say the
    borrower's verifier."""
    sentences = [m.group(0) for m in _SENTENCE.finditer(text)]
    tail = _SENTENCE.sub("", text)
    if tail.strip():
        sentences.append(tail)
    return "".join(
        s for s in sentences if not is_unsafe_model_text(s) and not secret.search(s)
    ).strip()


# Sentences that ask for or talk about the verifier. Dropped from a reply when the call has
# deliberately set verification aside (a busy caller being offered a callback).
_VERIFIER_TALK = re.compile(
    r"last (?:four|4) digits|date of birth|birth ?date|verif|identity|आखिरी चार अंक|जन्म ?तिथि|पहचान",
    re.I,
)


# A lead-in is followed by the application's own line, so it never says goodbye or promises
# what the team will do (only the application knows what happens next); before verification
# it carries no numbers at all (nothing account-related may be said, and a verifier the
# caller just spoke is never echoed).
_LEAD_IN_DROP = re.compile(
    r"\b(?:good\s?bye|bye|take care|have a (?:good|nice|great) (?:day|evening))\b|अलविदा|"
    r"शुभ दिन|ध्यान रखें|\bteam\b|टीम",
    re.I,
)
# Before verification the caller may not be the borrower: the loan itself is not mentioned.
_ACCOUNT_TALK = r"\bloan|\bemi\b|\binstal|\bpayment|\bdues?\b|\boverdue|लोन|ऋण|ईएमआई|किस्त|भुगतान"
# Nor does it claim the caller is confirmed ("glad we could confirm it's you"): only the
# application's check does that. "Thanks for confirming." (their name) stays.
_CLAIMS_CONFIRMED = (
    r"\bconfirm\w*\b.*\b(?:it'?s you|you'?re|you are|your identity|who you are)\b|\bverified\b|"
    # Nor whether the value just given is right or wrong: it has not been checked yet.
    r"\b(?:that|it|this|those|these)(?:['’]s| is| are)(?: not|n['’]t)? (?:quite )?"
    r"(?:correct|incorrect|right|wrong)\b|\b(?:does|do|did)(?: not|n['’]t) match\b|"
    r"(?:जन्म ?तिथि|अंक|नंबर)[^।?!]*(?:सही|गलत|ग़लत) (?:है|हैं|नहीं)"
)
_LEAD_IN_DROP_UNVERIFIED = re.compile(
    rf"{_LEAD_IN_DROP.pattern}|[0-9०-९]|{_VERIFIER_TALK.pattern}|{_ACCOUNT_TALK}|"
    rf"{_CLAIMS_CONFIRMED}",
    re.I,
)
# While verifying, the reply has its own prompt and may answer anything about the check; only
# what must never be said before verification is dropped.
_VERIFYING_DROP = re.compile(
    rf"{_LEAD_IN_DROP.pattern}|[0-9०-९](?!\s*-?\s*(?:digit|अंक))|{_ACCOUNT_TALK}|"
    rf"{_CLAIMS_CONFIRMED}",
    re.I,
)
# The application narrates its own actions ("One moment, let me check that.") and reads every
# date back itself; a lead-in doing either says it twice.
_LEAD_IN_ACTION = (
    r"\b(?:let me|i'?ll|i will|i'?m going to)\s+(?:just\s+)?(?:check|confirm|verify|look)|"
    r"\b(?:i'?ve|i have|i)\s+(?:just\s+)?(?:checked|looked|verified)\b|"
    r"\bi'?m (?:just )?(?:going to )?check(?:ing)?\b|"
    r"\bone moment\b|\bजाँच|एक पल|"
    # Telling the borrower what they must do is a lecture, whatever it is about.
    r"\byou(?:['’]ll)? (?:\w+ )?(?:must|have to|need to|ought to|should)\b|"
    r"आपको[^।?!]*(?:ना|ने|नी) (?:होगा|होगी|होंगे|पड़ेगा|पड़ेगी|चाहिए)|"
    # Only the application changes or records anything ("I'll go ahead and update the due date").
    r"\b(?:let me|i'?ll|i will|i'?m going to|i can)\s+(?:just\s+)?(?:go ahead and\s+)?"
    r"(?:update|change|adjust|move|record|note|make a note|arrange|set up|schedule)\b|"
    r"\b(?:i'?ve|i have)\s+(?:just\s+)?(?:updated|changed|adjusted|moved|recorded|noted|"
    r"arranged|scheduled|made a note)\b|"
    # The stored record is the application's to quote: "our records show you owe" is no
    # answer to someone who has just disputed it.
    r"\bour records\b|"
    # "दूँगा / करूंगा" is the caller's voice; Priya speaks in the feminine.
    r"ू[ँं]गा(?!\w)"
)
# A commitment ("I'll process the payment", "so we'll make sure to update the account") is
# the application's to make, whatever the verb, and the sentences after it go on describing
# it ("You won't need to do anything else"). Only offers to speak or help pass. The same goes
# for saying something is already done ("I've sent you the link"): the model speaks before
# any tool has run, so it cannot know.
_LEAD_IN_COMMITS = re.compile(
    r"\b(?:i|we)(?:['’]ll| will)\s+(?!(?:be (?:happy|glad)|not|never|repeat|say|explain|tell)\b)|"
    r"\bi can (?:\w+ )?(?:guide|process|send|make)\b|\bi can help you (?:make|pay)\b|"
    r"\b(?:i|we)(?:['’]ve| have)\s+(?:(?:just|already|now|also)\s+)*"
    r"(?!(?:mentioned|asked|explained|noticed|called|tried|wanted|needed)\b)"
    r"(?:\w+(?:ed|ent|ade|one|iven|aken)|set up|put)\b|"
    r"\b(?:i|we)\s+(?:just\s+)?sent\b|\b(?:has|have) been (?:\w+ly )?(?:\w+ed|sent|made|set up)\b|"
    r"(?:मैंने|मैने|हमने)[^।?!]*(?:भेज|कर|बना|बदल) (?:दिया|दी|दिए|लिया|ली)|भेज (?:दिया|दी) (?:गया|गई|है)",
    re.I,
)
_MONTHS = (
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|"
    r"december)\b|\b\d{1,2}(?:st|nd|rd|th)\b|जनवरी|फ़रवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|"
    r"सितंबर|अक्टूबर|नवंबर|दिसंबर"
)
# How many recent caller turns (words and reading) the lead-in sees.
_EARLIER_TURNS = 4
# Turns (caller and agent) given to the models word for word; older ones are summed up.
_HISTORY_TURNS = 6
# Longest wait for a cut-off turn to be understood before replying to the next one.
_CATCH_UP_SECONDS = 2.0
_LOSS = re.compile(
    r"\b(?:your|the) loss\b|\bpassing\b|\bcondolences?\b|दुखद|दुःखद|संवेदना|श्रद्धांजलि|दुख हुआ|दुःख हुआ", re.I
)
_WELL_WISHES = re.compile(r"\bbest wishes\b|\bcongrat|शुभकामना|बधाई", re.I)
_CONDOLENCE = re.compile(r"\bsorry\b|\bcondolences?\b|दुख|दुःख|अफ़सोस|अफसोस|संवेदना|खेद", re.I)
_SAYS_AUTOMATED = re.compile(
    r"\bautomated\b|\bvirtual assistant\b|\bAI\b|\bbot\b|स्वचालित|ऑटोमेटेड", re.I
)


# A short acknowledgement opening an application line ("I understand.", "Thanks for letting
# me know."); after a lead-in, which already acknowledged the caller, it is left out.
_SHORT_ACK = re.compile(
    r"^\s*(?:thanks|thank you|i understand|understood|i'm sorry|sorry|okay|ok|sure|got it|"
    r"no problem|मैं समझती हूँ|ठीक है|धन्यवाद|बताने के लिए धन्यवाद|मुझे यह सुनकर दुख हुआ)",
    re.I,
)


def _same_sentence(first: str, second: str) -> bool:
    """Two sentences that say the same thing: identical, or (four words or more each) most
    words shared."""
    a = set(_normalize(first).split())
    b = set(_normalize(second).split())
    if not a or not b:
        return False
    if a == b:
        return True
    return min(len(a), len(b)) >= 4 and len(a & b) / min(len(a), len(b)) >= 0.8


_THANKS = re.compile(r"\bthank|धन्यवाद|शुक्रिया", re.I)


def _verifier_pattern(borrower: BorrowerRecord) -> re.Pattern[str]:
    """Matches the borrower's verifier in a sentence: the last four digits, spaced or not
    (an amount such as ₹4,821 is not one), or the year of birth."""
    value = borrower.verification_value.get_secret_value()
    digits = value if borrower.verification_type == "last4" else value[:4]
    spaced = r"[\s-]*".join(
        f"[{d}{chr(0x0966 + int(d))}]" if d.isdigit() else re.escape(d) for d in digits
    )
    words = r"[\s,-]+".join(_DIGIT_WORDS[int(d)] for d in digits if d.isdigit())
    return re.compile(rf"(?<![\d,.₹]){spaced}(?!\d|[,.]\d)|\b{words}\b", re.I)


_DIGIT_WORDS = (
    "(?:zero|oh)",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
)


def _repeats_earlier(sentence: str, earlier_words: frozenset[str] | None) -> bool:
    """A sentence of six or more words that adds nothing to what the agent already said in
    the call ("I'm Priya from Lumen Finance, and I need to verify your identity"). Sentences
    with numbers (amounts, dates) are never treated as repeats."""
    if not earlier_words or re.search(r"[0-9०-९]", sentence):
        return False
    words = set(_normalize(sentence).split())
    return len(words) >= 6 and len(words - earlier_words) / len(words) <= 0.1


def _restates(sentence: str, question: str | None) -> bool:
    """True when a sentence mostly repeats the question the application is about to ask."""
    if not question:
        return False
    words = set(_normalize(sentence).split())
    asked = set(_normalize(question).split())
    return bool(words) and len(words & asked) / len(words) >= 0.6


_CONTRAST = re.compile(r"\s*(?:however|but|लेकिन|मगर)\b", re.I)


class _QuestionFilter:
    """Streams a reply sentence by sentence, dropping question sentences, sentences that
    restate the application's own next question, and sentences already said last turn.

    TTS speaks whole sentences, so holding each sentence until it ends costs no latency.
    """

    def __init__(
        self,
        forward: Callable[[str], Awaitable[None]],
        app_question: str | None = None,
        previous: str | None = None,
        said_this_turn: str | None = None,
        *,
        drop_questions: bool = True,
        drop_pattern: re.Pattern[str] | None = None,
        earlier_words: frozenset[str] | None = None,
        stop_pattern: re.Pattern[str] | None = None,
    ) -> None:
        self._forward = forward
        # A sentence matching it is dropped together with everything after it.
        self._stop_pattern = stop_pattern
        self._stopped = False
        self._dropped_last = False
        self._drop_pattern = drop_pattern
        self._earlier_words = earlier_words
        self._app_question = app_question
        self._previous = previous
        self._said_this_turn = said_this_turn
        self._drop_questions = drop_questions
        self._buffer = ""
        self._condoled = False
        self.kept = ""
        # Sentences dropped only as repeats of earlier words, in case they answer a question.
        self.held = ""

    async def feed(self, chunk: str) -> None:
        self._buffer += chunk
        while (match := _SENTENCE.match(self._buffer)) is not None and match.end() > 0:
            if match.end() == len(self._buffer) and _MAYBE_DECIMAL.search(self._buffer):
                # "₹5,032." may go on with "50": only the next chunk tells.
                return
            sentence = match.group(0)
            self._buffer = self._buffer[match.end() :]
            await self._emit(sentence)

    async def finish(self) -> None:
        rest, self._buffer = self._buffer, ""
        await self._emit(rest)

    async def _emit(self, sentence: str) -> None:
        if not sentence.strip() or self._stopped:
            return
        kept = len(self.kept)
        # "However, ..." answers the sentence before it and makes no sense without it.
        if self._dropped_last and _CONTRAST.match(sentence):
            return
        await self._consider(sentence)
        self._dropped_last = len(self.kept) == kept

    async def _consider(self, sentence: str) -> None:
        if self._stop_pattern is not None and self._stop_pattern.search(sentence):
            self._stopped = True
            return
        if self._drop_questions and _is_question(sentence):
            return
        if is_unsafe_model_text(sentence):
            logger.warning("unsafe_model_sentence_dropped")
            return
        # After "sorry for your loss" nothing else belongs in a reply, least of all business.
        if self._condoled:
            return
        if _LOSS.search(sentence):
            self._condoled = True
            # The 8B model's Hindi condolences can carry "my best wishes"; the application
            # says its own line instead.
            if _WELL_WISHES.search(sentence):
                return
        if (
            _restates(sentence, self._app_question)
            or _restates(sentence, self._said_this_turn)
            or _said_before(sentence, self._previous)
            or (self._drop_pattern is not None and self._drop_pattern.search(sentence))
        ):
            return
        # The model sometimes says the same sentence twice in other words within one reply.
        if any(_same_sentence(sentence, kept) for kept in _SENTENCE.findall(self.kept)):
            return
        if _repeats_earlier(sentence, self._earlier_words):
            self.held += sentence
            return
        self.kept += sentence
        await self._forward(sentence)


# Common Hindi words as they appear in Roman-script (Hinglish) transcripts. Words that are
# also ordinary English ("main", "do", "hi", "to") are left out.
_ROMAN_HINDI = frozenset(
    "haan haanji ha nahi nahin hai hain hoon hun bol bolo boliye raha rahi rahe kar karo "
    "karunga karungi dunga dungi denge kijiye ji mera meri mere mujhe aap aapka aapki kya "
    "kyun kyon theek thik accha acha achha abhi baad tak ko ka ki se paisa paise din mahina "
    "baje shaam subah raat kal parso samajh bhai bhaiya matlab sahi galat bilkul ruko "
    "chahiye wala wali".split()
)


def _turn_language(text: str) -> Language | None:
    """Majority language of the caller's words; None when mixed evenly or empty.

    Hindi counts whether written in Devanagari or in Roman letters ("haan bolo, main
    Arjun hoon"): speech recognition sometimes transcribes Hindi in Roman script.
    """
    words = text.split()
    hindi = sum(1 for word in words if is_hindi_text(word))
    roman_hindi = sum(1 for word in words if _bare(word) in _ROMAN_HINDI)
    latin = sum(1 for word in words if re.search(r"[A-Za-z]", word) and not is_hindi_text(word))
    hindi += roman_hindi
    latin -= roman_hindi
    if hindi > latin:
        return Language.HI_IN
    if latin > hindi:
        return Language.EN_IN
    return None


def _bare(word: str) -> str:
    return re.sub(r"[^a-z]", "", word.casefold())


# Intents that describe the borrower's goal for the account (kept in state.intent).
_ACCOUNT_INTENTS = frozenset(
    {
        Intent.PROMISE_TO_PAY,
        Intent.CALLBACK_REQUESTED,
        Intent.PAYMENT_LINK_REQUESTED,
        Intent.HARDSHIP,
        Intent.CONCESSION_REQUEST,
        Intent.DISPUTE,
        Intent.NOT_MY_LOAN,
        Intent.REQUEST_HUMAN,
        Intent.STOP,
        Intent.ALREADY_PAID,
        Intent.REFUSE_TO_PAY,
    }
)
# Turns that carry nothing to act on: an acknowledgement, a greeting, unclear speech.
_NOTHING_NEW = frozenset(
    {Intent.OTHER, Intent.AFFIRM, Intent.DECLINE, Intent.CONFIRM_IDENTITY, Intent.UNCLEAR}
)
# The account intent each pending yes/no question is about.
_PENDING_TOPICS: dict[str, Intent] = {
    "payment_link_consent": Intent.PAYMENT_LINK_REQUESTED,
    "promise_date": Intent.PROMISE_TO_PAY,
    "callback_date": Intent.CALLBACK_REQUESTED,
}
# Verified-call meanings that end the call: outcome, closing line, end reason, escalation.
_VERIFIED_CLOSINGS: dict[Intent, tuple[CallOutcome, str, EndReason, str | None]] = {
    Intent.ALREADY_PAID: (
        CallOutcome.ALREADY_PAID,
        "already_paid_noted",
        EndReason.AGENT_CLOSED,
        None,
    ),
    Intent.HARDSHIP: (CallOutcome.ESCALATED, "hardship_noted", EndReason.HANDOFF, "hardship"),
    # The reply says the team can look at it; this makes that true instead of looping.
    Intent.CONCESSION_REQUEST: (
        CallOutcome.ESCALATED,
        "concession_noted",
        EndReason.HANDOFF,
        "concession_request",
    ),
    Intent.DISPUTE: (CallOutcome.DISPUTE, "dispute_noted", EndReason.HANDOFF, "dispute"),
    # After verification the caller is the borrower, so a denial is about the loan itself.
    Intent.NOT_MY_LOAN: (
        CallOutcome.NOT_MY_LOAN,
        "dispute_noted",
        EndReason.HANDOFF,
        "not_my_loan",
    ),
    Intent.WRONG_NUMBER: (
        CallOutcome.NOT_MY_LOAN,
        "dispute_noted",
        EndReason.HANDOFF,
        "not_my_loan",
    ),
    Intent.THIRD_PARTY: (
        CallOutcome.NOT_MY_LOAN,
        "dispute_noted",
        EndReason.HANDOFF,
        "not_my_loan",
    ),
}


class TextCallAgent:
    """A single-call text harness with exact verification and explicit tool consent."""

    def __init__(
        self,
        session: ActiveCallSession,
        llm: LLMAdapter,
        payment_link_tool: PaymentLinkTool,
        call_repository: CallRepository,
        outbox: JsonlOutbox,
        *,
        handoff_adapter: HandoffAdapter | None = None,
        clock=None,
        confidence_floor: float = 0.65,
        parallel_reply: bool = False,
        tool_progress_after_seconds: float = 3.0,
        tool_timeout_seconds: float = 12.0,
        verifier_grace_seconds: float = 0.0,
    ) -> None:
        if not 0 <= confidence_floor <= 1:
            raise ValueError("confidence_floor must be between 0 and 1")
        self.session = session
        self.state: CallSessionState = session.state
        self._llm = llm
        self._payment_link_tool = payment_link_tool
        self._call_repository = call_repository
        self._outbox = outbox
        self._handoff_adapter = handoff_adapter
        self._clock = clock or (lambda: datetime.now(UTC))
        self._confidence_floor = confidence_floor
        self._started = False
        self._final_reply: AgentReply | None = None
        self._final_outcome: OutcomeRecord | None = None
        self._seen_final_utterances: set[str] = set()
        self._event_sequence = 0
        # True once any text of the current caller turn reached on_response_chunk.
        # Fallback lines must then be streamed too, or the browser never speaks them.
        self._turn_streamed = False
        self._turn_utterance_id: str | None = None
        self._turn_unrecorded_stream: list[str] = []
        # Set once this turn did something irreversible (verifier checked, tool called,
        # call closed); an unheard turn without side effects can be undone on barge-in.
        self._turn_side_effects = False
        # The verifier is never spoken by the model, not even back to the verified caller.
        self._secret = _verifier_pattern(session.state.borrower)
        self._ai_disclosed_this_turn: str | None = None
        # The understand step can re-flag the turn right after the disclosure (the question
        # is still in the history); the line is not spoken twice in a row.
        self._ai_disclosed_last_turn = False
        self._turn_snapshot: CallSessionState | None = None
        self._turn_count_snapshot = 0
        self._turn_completed = False
        self._turn_caller_text: str | None = None
        # Caller words from a reply cancelled before anything was heard or decided;
        # prepended to the next utterance so both reach the model as one turn.
        self._carry_over: str | None = None
        self._other_language_turns = 0
        # Parallel turns: the reply (lead-in) is written while the caller's words are being
        # understood, from the previous turn's understanding; the app routes on this turn's.
        self._parallel_reply = parallel_reply
        # A slow tool gets a second spoken line after this long, and gives up after the
        # timeout (the caller is told it did not work), so there is never long dead air.
        self._tool_progress_after = tool_progress_after_seconds
        self._tool_timeout = tool_timeout_seconds
        # The verifier check commits only after this pause (while "One moment, let me check
        # that." plays). A caller who cuts in before then ("…actually, it's 4821") leaves the
        # call as it was: no attempt used, nothing decided. The same pause for a match and a
        # mismatch, so the timing never hints at the result.
        self._verifier_grace = verifier_grace_seconds
        # What the caller said and meant in recent turns, for the next lead-in. Kept through
        # barge-ins; an undone turn (nothing heard, words carried over) is dropped with it.
        self._understood_turns: list[dict[str, str]] = []
        self._understood_turns_snapshot = 0
        self._ai_disclosed_in_call = False
        # A cut-off turn's words and its understand step, still running in the background.
        self._pending_understanding: tuple[str, asyncio.Task[Understanding]] | None = None
        self._turn_parallel = False
        self._turn_lead_in = ""  # what the lead-in said this turn (spoken)
        self._lead_in: str | None = None  # lead-in text not yet part of a recorded reply
        self._turn_line: str | None = None
        self._previous_turn_line: str | None = None

    @property
    def call_date(self) -> date:
        started = self.state.started_at
        if started.tzinfo is None:
            raise ValueError("call started_at must be timezone-aware")
        return started.astimezone(IST).date()

    @property
    def final_outcome(self) -> OutcomeRecord | None:
        """Outcome written when the call reaches its terminal state."""
        return self._final_outcome

    async def start(self) -> AgentReply:
        if self._final_reply is not None:
            return self._final_reply
        if self._started:
            return self._agent_reply(self._opening_line())
        self._started = True
        # Keep call setup immediate. The LLM handles the caller's first turn;
        # waiting on generation here leaves microphone frames unconsumed.
        return self._agent_reply(self._opening_line())

    async def close_unanswered(self) -> AgentReply:
        """Close safely after the configured silence prompts receive no reply."""
        return await self._finish(
            CallOutcome.INFORMATION_UNCLEAR,
            self._line("silence_close"),
            EndReason.SILENCE,
        )

    async def handle_transcript(
        self,
        event: TranscriptEvent,
        *,
        on_response_chunk: Callable[[str], Awaitable[None]] | None = None,
    ) -> AgentReply | None:
        if event.call_id != self.state.call_id:
            raise ValueError("transcript call_id does not match active call")
        if not event.is_final:
            return None
        key = str(event.utterance_id)
        if key in self._seen_final_utterances:
            return None
        self._seen_final_utterances.add(key)
        if self._final_reply is not None:
            return self._final_reply
        self._begin_turn(key)
        text = self._with_carry_over(event.text)
        self._update_language(text)
        if self.state.phase == CallPhase.VERIFYING and self.state.awaiting_confirmation is None:
            # Verifier digits often carry low confidence or disagreeing alternatives; the
            # local comparison is the check, so they skip the confidence gates below.
            return await self._handle_caller_text(text, on_response_chunk)
        if event.boundary_fallback and not event.segment_final:
            return await self._handle_uncertain_input(text, on_response_chunk)
        if event.confidence is not None and event.confidence < self._confidence_floor:
            return await self._handle_uncertain_input(text, on_response_chunk)
        if self._alternatives_disagree(event):
            return await self._handle_uncertain_input(text, on_response_chunk)
        return await self._handle_caller_text(text, on_response_chunk)

    async def handle_text(
        self,
        text: str,
        *,
        on_response_chunk: Callable[[str], Awaitable[None]] | None = None,
    ) -> AgentReply:
        if self._final_reply is not None:
            return self._final_reply
        self._begin_turn(None)
        text = self._with_carry_over(text)
        self._update_language(text)
        return await self._handle_caller_text(text, on_response_chunk)

    async def _handle_caller_text(
        self,
        text: str,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> AgentReply:
        """One caller turn: understand it, then route by phase and meaning.

        The model reads what the caller meant (Understanding) before any reply is written; the
        application applies that meaning to the call state under its own rules, and asks the
        model for a reply only where a model-written reply is needed.
        """
        text = text.strip()
        if not text or self._is_filler(text):
            return await self._handle_uncertain_input(text, on_response_chunk)
        if self.state.phase == CallPhase.VERIFIED:
            self.state.phase = CallPhase.INTENT
        if self.state.phase == CallPhase.VERIFYING and self.state.verification_attempts >= 2:
            self._record_user(text)
            self.state.verification = VerificationStatus.FAIL
            return await self._finish(
                CallOutcome.ESCALATED,
                self._line("verification_failed_close"),
                EndReason.HANDOFF,
                escalation_reason="verification_failed",
                escalate=True,
            )

        await self._catch_up(on_response_chunk)
        context = self._llm_context(text)
        # Commit the caller turn before awaiting the model so an interruption cannot make
        # the next model call forget what the caller just said.
        self._record_user(text)
        understanding = self._quick_answer(text)
        if understanding is None:
            try:
                if self._parallel_reply:
                    understanding = await self._understand_with_lead_in(context, on_response_chunk)
                else:
                    understanding = await self._llm.interpret(context)
            except InvalidModelOutput:
                # Treated like speech that could not be made out: say so and ask again.
                logger.warning("interpret_invalid call_id=%s", self.state.call_id)
                return await self._handle_uncertain_input(text, on_response_chunk)
            except Exception:
                logger.exception("interpret_failed call_id=%s", self.state.call_id)
                return await self._technical_failure(on_response_chunk)
        self._remember_understanding(text, understanding)
        understanding = self._apply_answer(understanding)
        if understanding.says_goodbye:
            self.state.goodbyes += 1
        if (
            understanding.asks_if_automated
            and understanding.verifier_value is None  # giving digits asks nothing
            # Said once by the application; asked again, the reply itself answers.
            and not self._ai_disclosed_in_call
            and not self._ai_disclosed_last_turn
            and not _SAYS_AUTOMATED.search(self._turn_lead_in)
        ):
            self._ai_disclosed_in_call = True
            await self._say_automated(on_response_chunk)
        if self._should_let_go(text, understanding):
            reply = await self._let_go(on_response_chunk)
        else:
            reply = await self._answer_pending(text, understanding, context, on_response_chunk)
        if reply is None:
            reply = await self._route(text, understanding, context, on_response_chunk)
        disclosed = self._ai_disclosed_this_turn
        if (
            disclosed
            and on_response_chunk is None
            and not reply.response_text.startswith(disclosed)
        ):
            # Without streaming the caller hears only response_text, so it must carry the line.
            reply = reply.model_copy(update={"response_text": f"{disclosed} {reply.response_text}"})
        return reply

    async def _understand_with_lead_in(
        self,
        context: AgentContext,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> Understanding:
        """Parallel turn: the reply starts at once while the understand step runs beside it.

        The reply (a lead-in) has the conversation, the caller's words and the previous
        turn's understanding; it answers or acknowledges and never asks, closes or decides.
        This turn's understanding drives the application's routing, and the application's
        own line (a question, read-back, check or goodbye) follows the lead-in. The caller
        hears the lead-in instead of waiting for both model steps.
        """
        interpreting = asyncio.create_task(self._llm.interpret(context))
        try:
            lead_in, held = await self._lead_in_reply(context, on_response_chunk)
            # Shielded: cancelling this reply must not cancel the understand step.
            understanding = await asyncio.shield(interpreting)
        except asyncio.CancelledError:
            # Barge-in. The understand step carries on in the background, so the next reply
            # knows what this turn meant; `interrupted` drops it if the turn is undone.
            self._keep_understanding(context.current_transcript, interpreting)
            raise
        except BaseException:
            interpreting.cancel()
            raise
        if held and understanding.intent in {Intent.QUESTION, Intent.DECLINE}:
            # Held back as a repeat, but the caller asked for it again, or is wary and needs
            # the reason again: it is the answer.
            if on_response_chunk is not None:
                await self._stream(on_response_chunk, (" " + held) if lead_in else held)
            lead_in = f"{lead_in} {held}".strip()
        self._turn_parallel = True
        self._turn_lead_in = lead_in
        self._lead_in = lead_in or None
        return understanding

    def _keep_understanding(self, text: str, interpreting: asyncio.Task[Understanding]) -> None:
        self._drop_pending_understanding()
        # Read the result even if nobody waits for it, so a failure is not reported as lost.
        interpreting.add_done_callback(lambda task: task.cancelled() or task.exception())
        self._pending_understanding = (text, interpreting)

    def _drop_pending_understanding(self) -> None:
        if self._pending_understanding is not None:
            self._pending_understanding[1].cancel()
            self._pending_understanding = None

    async def _catch_up(self, on_response_chunk: Callable[[str], Awaitable[None]] | None) -> None:
        """Finish understanding the turn the caller cut off, before replying to the next one.

        It has nearly always finished while the caller was speaking. If not, they hear "Hmm,"
        and a short wait; past the limit the reply goes ahead with the words alone.
        """
        if self._pending_understanding is None:
            return
        text, interpreting = self._pending_understanding
        if not interpreting.done() and on_response_chunk is not None:
            await self._stream(on_response_chunk, self._line("thinking") + " ")
        await asyncio.wait({interpreting}, timeout=_CATCH_UP_SECONDS)
        if interpreting.done() and not interpreting.cancelled() and not interpreting.exception():
            self._remember_understanding(text, interpreting.result())
            # It belongs to the earlier turn: undoing this one must not remove it.
            self._understood_turns_snapshot = len(self._understood_turns)
        self._drop_pending_understanding()

    async def _lead_in_reply(
        self,
        context: AgentContext,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> tuple[str, str]:
        """The lead-in, streamed through the filters; returns (spoken, held back)."""
        context = context.model_copy(
            update={
                "lead_in": True,
                "earlier_turns": self._understood_turns[-_EARLIER_TURNS:],
            }
        )
        base = _LEAD_IN_DROP if context.verified else _LEAD_IN_DROP_UNVERIFIED
        if self.state.phase == CallPhase.OPENING:
            # The application asks "Am I speaking with ...?" itself.
            base = re.compile(rf"{base.pattern}|\bspeaking (?:with|to)\b|से बात कर रह", re.I)
        # A date other than the stored due date is the caller's (a promise, a callback):
        # the application reads it back, so the lead-in leaves it out.
        due_day = self.state.borrower.due_date.day
        drop = re.compile(
            rf"{base.pattern}|{_LEAD_IN_ACTION}|{self._secret.pattern}|{_CLAIMS_CONFIRMED}|"
            rf"^(?!.*(?<![0-9]){due_day}(?![0-9]))(?=.*(?:{_MONTHS}))|"
            # A month beside the due day and another day ("6 December ... December 20").
            rf"^(?=.*(?:{_MONTHS}))(?=.*(?<![0-9,.₹])(?!{due_day}(?![0-9]))[0-9]{{1,2}}(?![0-9,.]))",
            re.I | re.S,
        )
        # Sentences that only restate what the agent said earlier are held back; if the
        # caller turns out to have asked for it again, they are spoken after all.
        earlier_words = frozenset(
            word
            for turn in self.state.recent_turns
            if turn.role == "agent"
            for word in _normalize(turn.text).split()
        )

        async def discard(_: str) -> None:
            return None

        if self.state.phase == CallPhase.VERIFYING:
            drop = re.compile(rf"{_VERIFYING_DROP.pattern}|{self._secret.pattern}", re.I)
            earlier_words = None

        # Not filtered against the previous reply: asked "who is this?" again, the answer
        # is the same; a word-for-word repeat is regenerated by _decide instead.
        question_filter = _QuestionFilter(
            on_response_chunk or discard,
            drop_pattern=drop,
            earlier_words=earlier_words,
            stop_pattern=_LEAD_IN_COMMITS,
        )
        try:
            if on_response_chunk is None:
                decision = await self._decide(context, None)
                await question_filter.feed(decision.response_text)
            elif self.state.phase == CallPhase.VERIFYING:
                # Asked the same thing again, the same answer is right: no repeat check.
                await self._decide_once(context, question_filter.feed, None)
            else:
                await self._decide(context, question_filter.feed)
            await question_filter.finish()
        except Exception:
            logger.exception("lead_in_failed call_id=%s", self.state.call_id)
        return question_filter.kept.strip(), question_filter.held.strip()

    def _remember_understanding(self, text: str, understanding: Understanding) -> None:
        """Keep the last few turns' readings, each beside the caller's own words, so one
        misread summary cannot stand for the conversation."""
        entry = {"caller_said": text, "intent": understanding.intent.value}
        if understanding.summary:
            entry["summary"] = understanding.summary
        self._understood_turns = [*self._understood_turns, entry]

    def _summary_so_far(self) -> str | None:
        """A running summary of the turns that no longer fit in the conversation window, from
        the one-line summary the understand step already wrote for each."""
        older = self._understood_turns[:-_HISTORY_TURNS]
        return " ".join(turn.get("summary") or turn["caller_said"] for turn in older) or None

    def _take_lead_in(self) -> str:
        lead_in, self._lead_in = self._lead_in, None
        return lead_in or ""

    def _new_to_turn(self, line: str) -> str:
        """An application line after a lead-in, without the sentences the lead-in already
        said in other words ("I'm sorry to hear that." twice). Questions and goodbyes stay."""
        if not self._turn_lead_in:
            return line
        said = [m.group(0) for m in _SENTENCE.finditer(self._turn_lead_in)] or [self._turn_lead_in]
        sentences = [m.group(0) for m in _SENTENCE.finditer(line)]
        tail = _SENTENCE.sub("", line)
        if tail.strip():
            sentences.append(tail)
        if (
            len(sentences) > 1
            and len(sentences[0].split()) <= 5
            and _SHORT_ACK.search(sentences[0])
            # Sympathy is kept unless the lead-in already showed some.
            and not (
                _CONDOLENCE.search(sentences[0]) and not _CONDOLENCE.search(self._turn_lead_in)
            )
            and not _is_question(sentences[0])
        ):
            sentences = sentences[1:]
        kept = [
            sentence
            for sentence in sentences
            if _is_question(sentence)
            or _FAREWELL.search(sentence)
            or not any(_same_sentence(sentence, earlier) for earlier in said)
        ]
        return "".join(kept).strip()

    def _awaiting_yes_no(self) -> bool:
        """Whether the agent's last question can be answered with yes or no.

        A read-back ("…on 20 December?") or link consent can; "When would be a good time to
        call you back?" cannot, though the call is waiting on the same topic. Reading "call
        me tomorrow" as a yes there threw the date away and asked the same question again.
        """
        awaiting = self.state.awaiting_confirmation
        if awaiting == "promise_date":
            return self.state.pending_date_candidate is not None
        if awaiting == "callback_date":
            return self.state.pending_callback_candidate is not None
        return awaiting is not None

    def _quick_answer(self, text: str) -> Understanding | None:
        """A bare yes/no to a pending read-back needs no model call."""
        if not self._awaiting_yes_no() or len(text.split()) > 4:
            return None
        answer = classify_yes_no(text)
        if answer is None:
            return None
        return Understanding(intent=Intent.AFFIRM if answer else Intent.DECLINE)

    async def _say_automated(
        self, on_response_chunk: Callable[[str], Awaitable[None]] | None
    ) -> None:
        """Answer "am I talking to a bot?" honestly before anything else in the turn.

        Spoken and recorded as its own agent line (like the verifier acknowledgement); the
        rest of the turn is written after it and is told it was already said.
        """
        line = self._line("ai_disclosure")
        if on_response_chunk is not None:
            await self._stream(on_response_chunk, (" " if self._turn_streamed else "") + line + " ")
        self._record_agent(line)
        self._turn_unrecorded_stream.clear()
        self._ai_disclosed_this_turn = line

    def _apply_answer(self, understanding: Understanding) -> Understanding:
        """Read a yes/no answer to the pending question as affirm/decline.

        The intent names the topic ("send it" is about the link); the answer says whether
        the pending question was answered. A turn that raises something else (hardship, a
        stop request, a question) keeps its intent and is routed as usual.
        """
        awaiting = self.state.awaiting_confirmation
        if not self._awaiting_yes_no() or understanding.answer not in {"yes", "no"}:
            return understanding
        topic = _PENDING_TOPICS.get(awaiting)
        if understanding.intent not in {Intent.AFFIRM, Intent.DECLINE, Intent.OTHER, topic}:
            return understanding
        intent = Intent.AFFIRM if understanding.answer == "yes" else Intent.DECLINE
        return understanding.model_copy(update={"intent": intent})

    async def _route(
        self,
        text: str,
        understanding: Understanding,
        context: AgentContext,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> AgentReply:
        phase = self.state.phase
        if understanding.contact_died and (
            understanding.speaker == "someone_else"
            or (
                understanding.speaker != "contact"
                and understanding.intent in {Intent.THIRD_PARTY, Intent.WRONG_NUMBER}
            )
        ):
            # Before any other label: the 8B model sees the death but may still call the turn
            # "wrong number", and "sorry, wrong number" is no answer to a bereaved family.
            return await self._close_bereaved(on_response_chunk)
        if phase in {CallPhase.OPENING, CallPhase.VERIFYING}:
            understanding = self._validated_identity(text, understanding)
        intent = understanding.intent
        if intent == Intent.STOP:
            self.state.stop_requested = True
            return await self._close_with_reply(
                context,
                understanding,
                on_response_chunk,
                CallOutcome.STOP_REQUESTED,
                "stop_close",
                EndReason.BORROWER_ENDED,
            )
        if intent == Intent.REQUEST_HUMAN:
            return await self._close_with_reply(
                context,
                understanding,
                on_response_chunk,
                CallOutcome.ESCALATED,
                "escalation_noted",
                EndReason.HANDOFF,
                escalation_reason="caller_requested",
                escalate=True,
            )
        if intent == Intent.CALLBACK_REQUESTED:
            return await self._begin_callback(text, understanding, context, on_response_chunk)

        if phase in {CallPhase.OPENING, CallPhase.VERIFYING}:
            return await self._route_unverified(text, understanding, context, on_response_chunk)
        return await self._route_verified(text, understanding, context, on_response_chunk)

    def _should_let_go(self, text: str, understanding: Understanding) -> bool:
        """The caller is saying goodbye for the second time and this turn brings nothing to
        act on (not a yes to a pending question, a date, or a new request)."""
        if not understanding.says_goodbye or self.state.goodbyes < 2:
            return False
        intent = understanding.intent
        if intent == Intent.AFFIRM and self._awaiting_yes_no():
            return False
        if intent == Intent.PROMISE_TO_PAY:
            return self._promise_candidate(text, understanding).status == "missing"
        return intent in _NOTHING_NEW

    async def _let_go(
        self, on_response_chunk: Callable[[str], Awaitable[None]] | None
    ) -> AgentReply:
        verified = self.state.verification == VerificationStatus.PASS
        line = self._line("goodbye_close")
        await self._say(line, on_response_chunk, record=False)
        return await self._finish(
            CallOutcome.INFORMATION_UNCLEAR if verified else CallOutcome.VERIFICATION_DECLINED,
            line,
            EndReason.BORROWER_ENDED,
        )

    async def _route_unverified(
        self,
        text: str,
        understanding: Understanding,
        context: AgentContext,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> AgentReply:
        intent = understanding.intent
        if intent == Intent.WRONG_NUMBER:
            return await self._close_to_someone_else(
                on_response_chunk, CallOutcome.WRONG_NUMBER, "wrong_number_close"
            )
        if intent == Intent.THIRD_PARTY:
            return await self._close_to_someone_else(
                on_response_chunk, CallOutcome.THIRD_PARTY, "third_party_close"
            )
        # A verifier value is checked whenever it is given, even before we asked for it.
        if (
            understanding.verifier_value is not None
            and intent == Intent.VERIFIER
            and self.state.borrower.verification_type == "last4"
            and (
                re.fullmatch(r"\d{1,3}|\d{5,}", understanding.verifier_value)
                # The model completes "it's four eight" to four digits by itself.
                or says_fewer_than_four_digits(text)
            )
        ):
            # Cut off half way, or too many digits: not a wrong answer, so not an attempt.
            self.state.phase = CallPhase.VERIFYING
            line = self._line("verifier_incomplete")
            await self._say(line, on_response_chunk, record=False)
            return self._agent_reply(line)
        # While it is being asked for, that holds whatever else the turn was labelled: after "I
        # already paid" the next turn's digits kept that label and were ignored.
        if understanding.verifier_value is not None and (
            intent in {Intent.VERIFIER, Intent.CONFIRM_IDENTITY, Intent.AFFIRM, Intent.OTHER}
            or (self.state.phase == CallPhase.VERIFYING and intent != Intent.DECLINE)
        ):
            self.state.phase = CallPhase.VERIFYING
            return await self._check_verifier(understanding.verifier_value, on_response_chunk)

        if self.state.phase == CallPhase.OPENING:
            # "Yes, you are. But who's this?" is a question from the borrower: answered by
            # the reply, then the call moves on instead of asking who they are again.
            if intent in {Intent.CONFIRM_IDENTITY, Intent.AFFIRM} or understanding.speaker == (
                "contact"
            ):
                self.state.phase = CallPhase.VERIFYING
                self.state.verification_declines = 0  # refusals to say who they were
                return await self._ack_then_ask(
                    context, understanding, on_response_chunk, self._line("ask_verifier")
                )
            # Someone who will not say who they are is given the reason and asked again; only
            # a third refusal ends the call, politely. It is not recorded as a wrong number.
            if intent == Intent.DECLINE:
                self.state.verification_declines += 1
                if self.state.verification_declines >= 3:
                    line = self._line("unverified_close")
                    await self._say(line, on_response_chunk)
                    return await self._finish(
                        CallOutcome.VERIFICATION_DECLINED, line, EndReason.AGENT_CLOSED
                    )
            return await self._ack_then_ask(
                context, understanding, on_response_chunk, self._confirm_person_line()
            )

        # Verifying, no value given.
        if intent == Intent.DECLINE:
            self.state.verification_declines += 1
            # Like a wary caller in the opening, someone who will not give the verifier is
            # told why and asked again; only the third refusal ends the call.
            if self.state.verification_declines >= 3:
                line = self._line("unverified_close")
                await self._say(line, on_response_chunk)
                return await self._finish(
                    CallOutcome.VERIFICATION_DECLINED, line, EndReason.AGENT_CLOSED
                )
        return await self._ack_then_ask(
            context, understanding, on_response_chunk, self._ask_verifier_again()
        )

    def _ask_verifier_again(self) -> str:
        """The verifier question in words the previous reply did not use."""
        previous = _normalize(self._previous_agent_reply() or "")
        options = [self._line("ask_verifier_again"), self._line("ask_verifier_once_more")]
        return next((line for line in options if _normalize(line) not in previous), options[0])

    def _validated_identity(self, text: str, understanding: Understanding) -> Understanding:
        """Application checks on the model's reading of an unverified turn.

        - A complete date of birth in the caller's own words is read exactly (the 8B model
          turned "उन्नीस सौ अठासी" into 1989 even with the digits beside it). It is still one
          attempt, compared locally like any other.
        - When the model says the caller gave their account digits and their words hold one
          four-digit group, those digits are used: the model sometimes swaps two while copying
          ("four eight two one" came back as 4281). With several groups ("not 3657, 4821") the
          model's choice stands.
        - Closing as wrong number / third party cannot be undone, so it needs the model's own
          reading that someone other than the borrower is speaking. A caller who said it is
          them ("speaking, but I'm busy") is never closed as a third party, and one who only
          will not say who they are ("not telling you anything") is declining, not a wrong
          number. This holds in the opening and, after they confirmed their name, while
          verifying.
        """
        if self.state.borrower.verification_type == "dob":
            spoken = parse_spoken_dob(text)
            if spoken is not None:
                understanding = understanding.model_copy(
                    update={
                        "verifier_value": spoken.isoformat(),
                        "intent": (
                            Intent.VERIFIER
                            if understanding.intent in {Intent.OTHER, Intent.QUESTION}
                            else understanding.intent
                        ),
                    }
                )
        elif understanding.verifier_value is None and self.state.phase == CallPhase.VERIFYING:
            # The right digits are never missed because the model read the turn as something
            # else. Any other number ("I paid 4250") stays the model's to judge.
            groups = set(spoken_four_digit_groups(text))
            if len(groups) == 1 and verify_borrower_value(self.state.borrower, next(iter(groups))):
                understanding = understanding.model_copy(
                    update={"verifier_value": groups.pop(), "intent": Intent.VERIFIER}
                )
        elif understanding.verifier_value is not None:
            spoken_groups = set(spoken_four_digit_groups(text))
            if len(spoken_groups) == 1:
                understanding = understanding.model_copy(
                    update={"verifier_value": spoken_groups.pop()}
                )
        if (
            understanding.intent in {Intent.WRONG_NUMBER, Intent.THIRD_PARTY}
            and understanding.speaker == "contact"
        ):
            # The borrower is on the line; "busy, call later" is what remains of the reading.
            intent = (
                Intent.CALLBACK_REQUESTED
                if understanding.intent == Intent.THIRD_PARTY
                and self.state.phase == CallPhase.OPENING
                else Intent.CONFIRM_IDENTITY
            )
            understanding = understanding.model_copy(update={"intent": intent})
        elif (
            understanding.intent in {Intent.WRONG_NUMBER, Intent.THIRD_PARTY}
            and understanding.speaker != "someone_else"
        ):
            understanding = understanding.model_copy(update={"intent": Intent.DECLINE})
        return understanding

    async def _route_verified(
        self,
        text: str,
        understanding: Understanding,
        context: AgentContext,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> AgentReply:
        intent = understanding.intent
        if intent in _ACCOUNT_INTENTS:
            self.state.intent = intent
            self.state.unrecognized_turns = 0
        if intent != Intent.REFUSE_TO_PAY:
            self.state.refusals = 0

        if intent == Intent.PROMISE_TO_PAY:
            return await self._begin_promise(text, understanding, context, on_response_chunk)
        if intent == Intent.PAYMENT_LINK_REQUESTED:
            self.state.awaiting_confirmation = "payment_link_consent"
            self.state.payment_link_consent_confirmed = False
            return await self._ack_then_ask(
                context, understanding, on_response_chunk, self._line("ask_link_consent")
            )
        if intent == Intent.REFUSE_TO_PAY:
            # One calm reply that leaves the door open, then the refusal is respected.
            self.state.refusals += 1
            if self.state.refusals >= 2:
                return await self._close_with_reply(
                    context,
                    understanding,
                    on_response_chunk,
                    CallOutcome.REFUSED_TO_PAY,
                    "refusal_noted",
                    EndReason.AGENT_CLOSED,
                )
            reply = await self._reply(context, understanding, on_response_chunk, "refusal_offer")
            if self._turn_parallel:
                reply = await self._append(reply, self._line("refusal_offer"), on_response_chunk)
            return self._agent_reply(reply)
        closing = _VERIFIED_CLOSINGS.get(intent)
        if closing is not None:
            outcome, line_key, end_reason, escalation_reason = closing
            return await self._close_with_reply(
                context,
                understanding,
                on_response_chunk,
                outcome,
                line_key,
                end_reason,
                escalation_reason=escalation_reason,
                escalate=escalation_reason is not None,
            )

        # Questions, small talk, acknowledgements: the model answers and steers back.
        if intent not in {Intent.QUESTION, Intent.LANGUAGE_REQUEST}:
            self.state.unrecognized_turns += 1
            if self.state.unrecognized_turns >= 3:
                line = self._line("unclear_close")
                await self._say(line, on_response_chunk)
                return await self._finish(
                    CallOutcome.INFORMATION_UNCLEAR, line, EndReason.AGENT_CLOSED
                )
        return await self._ack_then_ask(
            context, understanding, on_response_chunk, self._line("ask_payment_plan")
        )

    async def _answer_pending(
        self,
        text: str,
        understanding: Understanding,
        context: AgentContext,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> AgentReply | None:
        """Apply an answer to a pending read-back; None when the turn is about something else."""
        awaiting = self.state.awaiting_confirmation
        if awaiting is None:
            return None
        if awaiting == "promise_date":
            reply = await self._answer_promise_readback(text, understanding, on_response_chunk)
        elif awaiting == "callback_date":
            reply = await self._answer_callback_readback(text, understanding, on_response_chunk)
        else:
            reply = await self._answer_link_consent(understanding, on_response_chunk)
        if reply is None and self._should_repeat_readback(understanding):
            # "Hello, are you there?" or "is there a late fee?": answered by the lead-in, but
            # the date still needs its yes. It is read back once more, not forgotten.
            if awaiting == "promise_date":
                self.state.repeated_readback = self.state.pending_date_candidate
                question = self._confirm_promise_date(self.state.pending_date_candidate)
            else:
                self.state.repeated_readback = self.state.pending_callback_candidate
                question = self._confirm_callback_time(self.state.pending_callback_candidate)
            answer = await self._reply(
                context, understanding, on_response_chunk, None, app_question=question
            )
            if not answer:
                question = f"{self._line('not_caught')} {question}"
            return self._agent_reply(await self._append(answer, question, on_response_chunk))
        if reply is None:
            # Not an answer to the read-back (hardship, a question, a new request): the
            # pending item is dropped and the turn is routed like any other.
            self._clear_pending()
        return reply

    def _should_repeat_readback(self, understanding: Understanding) -> bool:
        awaiting = self.state.awaiting_confirmation
        if (
            awaiting not in {"promise_date", "callback_date"}
            or not self._awaiting_yes_no()
            or understanding.intent in _ACCOUNT_INTENTS
        ):
            return False
        candidate = (
            self.state.pending_date_candidate
            if awaiting == "promise_date"
            else self.state.pending_callback_candidate
        )
        return candidate != self.state.repeated_readback

    def _clear_pending(self) -> None:
        self.state.awaiting_confirmation = None
        self.state.pending_date_candidate = None
        self.state.pending_callback_candidate = None
        self.state.facts.pop("promise_date_candidate", None)

    # ---- promise to pay -------------------------------------------------------------------

    def _promise_candidate(self, text: str, understanding: Understanding) -> DateParseResult:
        """The caller's explicit date wins; the model's date is used only when none was said.

        Weekday and day-of-month arithmetic by the 8B model is unreliable ("next Friday" came
        back as a Thursday), while dates.py resolves explicit dates exactly.
        """
        parsed = parse_payment_date(text, today=self.call_date)
        model_date = understanding.promise_date
        if parsed.status == "ambiguous" and model_date in parsed.candidates:
            # Several dates were said ("salary comes on the 15th, I'll pay on the 18th"); the
            # model picked one of them by meaning, and the read-back confirms it.
            if self._plausible_promise(model_date):
                return DateParseResult("found", value=model_date)
        if parsed.status == "missing" and understanding.promise_date is not None:
            if understanding.promise_date < self.call_date:
                return DateParseResult("past", value=understanding.promise_date)
            if self._plausible_promise(understanding.promise_date):
                return DateParseResult("found", value=understanding.promise_date)
        return parsed

    def _plausible_promise(self, value: date | None) -> bool:
        return value is not None and self.call_date <= value <= self.call_date + timedelta(60)

    async def _begin_promise(
        self,
        text: str,
        understanding: Understanding,
        context: AgentContext,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> AgentReply:
        """A promise is read back before it is recorded; every promise turn ends with the
        read-back or with a question asking for the date."""
        self.state.awaiting_confirmation = "promise_date"
        self.state.pending_date_candidate = None
        parsed = self._promise_candidate(text, understanding)
        if parsed.status == "past":
            return await self._say_line("past_date_clarify", on_response_chunk)
        if parsed.status in {"ambiguous", "invalid"}:
            return await self._say_line("ambiguous_date_clarify", on_response_chunk)
        if parsed.status == "found" and parsed.value == self.call_date:
            # Paying today is best done during the call: offer a link first.
            self.state.awaiting_confirmation = "payment_link_consent"
            self.state.payment_link_consent_confirmed = False
            self.state.pending_date_candidate = self.call_date
            return await self._ack_then_ask(
                context,
                understanding.model_copy(update={"promise_date": self.call_date}),
                on_response_chunk,
                self._line("pay_today_link_offer"),
            )
        if parsed.status == "found" and parsed.value is not None:
            candidate = parsed.value
            self.state.pending_date_candidate = candidate
            self._set_provisional_fact("promise_date_candidate", candidate)
            return await self._ack_then_ask(
                context,
                understanding.model_copy(update={"promise_date": candidate}),
                on_response_chunk,
                self._confirm_promise_date(candidate),
            )
        return await self._ack_then_ask(
            context,
            understanding.model_copy(update={"promise_date": None}),
            on_response_chunk,
            self._line("ask_promise_date"),
        )

    async def _answer_promise_readback(
        self,
        text: str,
        understanding: Understanding,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> AgentReply | None:
        intent = understanding.intent
        candidate = self.state.pending_date_candidate
        if intent not in {Intent.AFFIRM, Intent.DECLINE, Intent.PROMISE_TO_PAY}:
            # A bare date ("the 22nd") is still an answer to "which date?".
            if parse_payment_date(text, today=self.call_date).status == "missing":
                return None
        parsed = self._promise_candidate(text, understanding)
        new_date = parsed.value if parsed.status == "found" else None
        if new_date is not None and new_date != candidate:
            self.state.pending_date_candidate = new_date
            self._set_provisional_fact("promise_date_candidate", new_date)
            return await self._say(self._confirm_promise_date(new_date), on_response_chunk)
        if intent == Intent.AFFIRM or (intent == Intent.PROMISE_TO_PAY and new_date == candidate):
            if candidate is None:
                return await self._say_line("ask_promise_date", on_response_chunk)
            self.state.promise_date = candidate
            self.state.promise_date_confirmed = True
            self.state.intent = Intent.PROMISE_TO_PAY
            self._clear_pending()
            self._set_canonical_fact("promise_to_pay_date", candidate)
            line = self._promise_acknowledgement(candidate)
            await self._say(line, on_response_chunk, record=False)
            return await self._finish(CallOutcome.PROMISE_TO_PAY, line, EndReason.AGENT_CLOSED)
        if parsed.status == "past":
            return await self._say_line("past_date_clarify", on_response_chunk)
        if parsed.status in {"ambiguous", "invalid"}:
            return await self._say_line("ambiguous_date_clarify", on_response_chunk)
        if intent == Intent.DECLINE:
            self.state.pending_date_candidate = None
            self.state.facts.pop("promise_date_candidate", None)
            return await self._say_line("ask_correct_promise_date", on_response_chunk)
        return await self._say_line("ask_promise_date", on_response_chunk)

    # ---- callback ------------------------------------------------------------------------

    def _plausible_callback(self, value: datetime | None) -> bool:
        if value is None:
            return False
        local = value.astimezone(IST)
        return self.call_date <= local.date() <= self.call_date + timedelta(30)

    async def _begin_callback(
        self,
        text: str,
        understanding: Understanding,
        context: AgentContext,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> AgentReply:
        self.state.intent = Intent.CALLBACK_REQUESTED
        self.state.awaiting_confirmation = "callback_date"
        self.state.pending_callback_candidate = None
        self.state.pending_date_candidate = None
        parsed = parse_callback_datetime(text, today=self.call_date)
        candidate = parsed.value if parsed.status == "found" else None
        if candidate is None and parsed.status == "missing":
            if self._plausible_callback(understanding.callback_at):
                candidate = understanding.callback_at
        if candidate is not None:
            self.state.pending_callback_candidate = candidate
            return await self._say(self._confirm_callback_time(candidate), on_response_chunk)
        if parsed.status == "missing_time" and parsed.date_value is not None:
            self.state.pending_date_candidate = parsed.date_value
            return await self._say(self._ask_callback_time(parsed.date_value), on_response_chunk)
        if parsed.status in {"ambiguous", "past", "invalid"}:
            return await self._say_line("callback_clarify", on_response_chunk)
        unverified = self.state.verification != VerificationStatus.PASS
        return await self._ack_then_ask(
            context,
            understanding.model_copy(update={"callback_at": None}),
            on_response_chunk,
            self._line("ask_callback_datetime"),
            # A busy caller is offered a callback, not pressed for the verifier.
            drop_pattern=_VERIFIER_TALK if unverified else None,
        )

    async def _answer_callback_readback(
        self,
        text: str,
        understanding: Understanding,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> AgentReply | None:
        intent = understanding.intent
        candidate = self.state.pending_callback_candidate
        parsed = parse_callback_datetime(text, today=self.call_date)
        about_time = parsed.status != "missing" or parse_time(text) is not None
        if not about_time and intent not in {
            Intent.AFFIRM,
            Intent.DECLINE,
            Intent.CALLBACK_REQUESTED,
        }:
            return None
        if self.state.pending_date_candidate is not None and parsed.status != "found":
            parsed_time = parse_time(text)
            if parsed_time is not None:
                new = datetime.combine(self.state.pending_date_candidate, parsed_time, tzinfo=IST)
                self.state.pending_callback_candidate = new
                self.state.pending_date_candidate = None
                return await self._say(self._confirm_callback_time(new), on_response_chunk)
        new = parsed.value if parsed.status == "found" else None
        if new is None and parsed.status == "missing" and intent == Intent.CALLBACK_REQUESTED:
            if self._plausible_callback(understanding.callback_at):
                new = understanding.callback_at
        if new is not None and new != candidate:
            self.state.pending_callback_candidate = new
            self.state.pending_date_candidate = None
            return await self._say(self._confirm_callback_time(new), on_response_chunk)
        if intent == Intent.AFFIRM or (new is not None and new == candidate):
            if candidate is None:
                return await self._say_line("ask_callback_datetime", on_response_chunk)
            self.state.callback_at = candidate
            self._clear_pending()
            self._set_canonical_fact("callback_at", candidate)
            line = self._callback_acknowledgement(candidate)
            await self._say(line, on_response_chunk, record=False)
            return await self._finish(
                CallOutcome.CALLBACK_REQUESTED,
                line,
                EndReason.AGENT_CLOSED,
                callback_requested=True,
            )
        if parsed.status == "missing_time" and parsed.date_value is not None:
            self.state.pending_date_candidate = parsed.date_value
            self.state.pending_callback_candidate = None
            return await self._say(self._ask_callback_time(parsed.date_value), on_response_chunk)
        if parsed.status in {"ambiguous", "past", "invalid"}:
            return await self._say_line("callback_clarify", on_response_chunk)
        self.state.pending_callback_candidate = None
        if self._asked_last_turn(self._line("ask_callback_datetime")):
            # Busy and still no time after being asked once: do not press. A callback with
            # no time is recorded and the team picks the time.
            line = self._line("callback_later_close")
            await self._say(line, on_response_chunk, record=False)
            return await self._finish(
                CallOutcome.CALLBACK_REQUESTED,
                line,
                EndReason.AGENT_CLOSED,
                callback_requested=True,
            )
        return await self._say_line("ask_callback_datetime", on_response_chunk)

    def _asked_last_turn(self, question: str) -> bool:
        previous = self._previous_agent_reply()
        return previous is not None and _normalize(previous).endswith(_normalize(question))

    # ---- payment link --------------------------------------------------------------------

    async def _answer_link_consent(
        self,
        understanding: Understanding,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> AgentReply | None:
        if understanding.intent not in {Intent.AFFIRM, Intent.DECLINE}:
            return None
        self.state.awaiting_confirmation = None
        paying_today = self.state.pending_date_candidate == self.call_date
        if understanding.intent == Intent.DECLINE:
            self.state.payment_link_consent_confirmed = False
            if paying_today:
                # They will pay today another way: read the date back before recording it.
                self.state.awaiting_confirmation = "promise_date"
                self._set_provisional_fact("promise_date_candidate", self.call_date)
                readback = self._confirm_promise_date(self.call_date)
                return await self._say(readback, on_response_chunk)
            return await self._say_line("link_declined", on_response_chunk)
        self.state.pending_date_candidate = None

        self._turn_side_effects = True
        self.state.payment_link_consent_confirmed = True
        self.state.phase = CallPhase.TOOL_PENDING
        # A real payment-link service can take seconds: speak a holding line first so the
        # caller never sits in silence while the tool runs (same pattern as "checking").
        holding = self._line("creating_link")
        if on_response_chunk is not None:
            prefix = " " if self._turn_streamed else ""
            await self._stream(on_response_chunk, prefix + holding + " ")
        self._record_agent(holding)
        self._turn_unrecorded_stream.clear()
        request = PaymentLinkRequest(
            call_id=self.state.call_id,
            borrower_id=self.state.borrower_id,
            idempotency_key=f"{self.state.call_id}:payment-link",
            consent_confirmed=True,
        )
        result = await self._run_tool(
            self._payment_link_tool.create_payment_link(request), on_response_chunk
        )
        if result is None or not result.succeeded or result.status != PaymentLinkStatus.SENT:
            self.state.payment_link_status = PaymentLinkStatus.FAILED
            self.state.phase = CallPhase.INTENT
            self.state.payment_link_consent_confirmed = False
            return await self._say_line("link_failed", on_response_chunk)
        self.state.payment_link_status = PaymentLinkStatus.SENT
        line = self._line("link_sent")
        await self._say(line, on_response_chunk, record=False)
        return await self._finish(CallOutcome.PAYMENT_LINK_SENT, line, EndReason.AGENT_CLOSED)

    async def _run_tool(
        self,
        call: Awaitable[PaymentLinkResult],
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> PaymentLinkResult | None:
        """Run a tool call after its holding line. Still running after a few seconds: the
        caller hears that it is still in progress. Past the timeout, or on an error: None."""
        task = asyncio.ensure_future(call)
        try:
            done, _ = await asyncio.wait({task}, timeout=self._tool_progress_after)
            if not done:
                line = self._line("tool_still_working")
                if on_response_chunk is not None:
                    await self._stream(on_response_chunk, " " + line + " ")
                self._record_agent(line)
                self._turn_unrecorded_stream.clear()
                remaining = max(0.0, self._tool_timeout - self._tool_progress_after)
                done, _ = await asyncio.wait({task}, timeout=remaining)
            if not done:
                logger.warning("tool_timeout call_id=%s", self.state.call_id)
                return None
            return task.result()
        except Exception:
            logger.exception("tool_failed call_id=%s", self.state.call_id)
            return None
        finally:
            if not task.done():
                task.cancel()

    # ---- verification --------------------------------------------------------------------

    async def _check_verifier(
        self,
        supplied: str,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> AgentReply:
        """Acknowledge, compare locally, then let the model voice the result."""
        acknowledgement = self._line("checking")
        if on_response_chunk is not None:
            prefix = " " if self._turn_streamed else ""
            await self._stream(on_response_chunk, prefix + acknowledgement + " ")
        self._record_agent(acknowledgement)
        self._turn_unrecorded_stream.clear()
        if self._verifier_grace > 0:
            # Barge-in during this pause cancels the turn before anything is committed.
            await asyncio.sleep(self._verifier_grace)
        matched = verify_borrower_value(self.state.borrower, supplied)
        self._turn_side_effects = True
        self.state.verification_attempts += 1
        if matched:
            self.state.verification = VerificationStatus.PASS
            self.state.phase = CallPhase.VERIFIED
            self.state.unrecognized_turns = 0
            self._load_canonical_account_facts()
            response = await self._model_disclosure(on_response_chunk)
            return self._agent_reply(response)
        self.state.verification = VerificationStatus.FAIL
        if self.state.verification_attempts >= 2:
            closing_line = self._line("verification_failed_close")
            await self._stream_fallback(closing_line, on_response_chunk)
            return await self._finish(
                CallOutcome.ESCALATED,
                closing_line,
                EndReason.HANDOFF,
                escalation_reason="verification_failed",
                escalate=True,
            )
        # The app says it did not match, in fixed words: a model-written retry once echoed
        # its previous reply ("I will check the details you provided") and never said so.
        line = self._line("verification_retry")
        await self._say(line, on_response_chunk, record=False)
        return self._agent_reply(line)

    # ---- replies -------------------------------------------------------------------------

    async def _reply(
        self,
        context: AgentContext,
        understanding: Understanding,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
        fallback_key: str | None,
        *,
        hints: dict[str, str] | None = None,
        call_ending: bool = False,
        app_question: str | None = None,
        drop_pattern: re.Pattern[str] | None = None,
    ) -> str:
        """Model-written reply for an understood turn; an application line if the model fails.

        On a closing turn, or when the application asks the next question itself, the reply
        is streamed without question sentences.
        """
        drop_pattern = (
            self._secret
            if drop_pattern is None
            else re.compile(rf"{drop_pattern.pattern}|{self._secret.pattern}", re.I | re.S)
        )
        hints = dict(hints or {})
        if self._turn_parallel and "tell_account_facts" not in hints:
            # The lead-in already answered this turn; the application's line follows it.
            return self._take_lead_in()
        if self._ai_disclosed_this_turn:
            hints["already_said_this_turn"] = self._ai_disclosed_this_turn
        context = context.model_copy(
            update={
                "understanding": understanding,
                "spoken_hints": hints,
                "call_ending": call_ending,
                "app_question": app_question,
            }
        )
        drop_questions = call_ending or app_question is not None
        said_this_turn = self._ai_disclosed_this_turn
        # Saying again what the agent already said in the call adds nothing, unless the
        # caller asked a question, when repeating is the answer ("who is this?"), or has not
        # yet said who they are: telling a wary caller again why we call is the answer.
        earlier_words = (
            None
            if understanding.intent == Intent.QUESTION or self.state.phase == CallPhase.OPENING
            else frozenset(
                word
                for turn in self.state.recent_turns
                if turn.role == "agent"
                for word in _normalize(turn.text).split()
            )
        )
        filtered = True
        # Asked a question, the answer may repeat what was said ("who is this?").
        previous = None if understanding.intent == Intent.QUESTION else self._previous_agent_reply()
        question_filter = (
            _QuestionFilter(
                on_response_chunk,
                app_question,
                previous,
                said_this_turn,
                drop_questions=drop_questions,
                drop_pattern=drop_pattern,
                earlier_words=earlier_words,
            )
            if filtered and on_response_chunk is not None
            else None
        )
        try:
            decision = await self._decide(
                context, question_filter.feed if question_filter else on_response_chunk
            )
            if question_filter is not None:
                await question_filter.finish()
                kept = question_filter.kept.strip()
                if not kept and app_question is None and not call_ending:
                    # Everything was a repeat and the app adds nothing: better the model's
                    # words than silence.
                    kept = _safe_sentences(decision.response_text, self._secret)
                    if not kept and fallback_key is not None:
                        kept = self._line(fallback_key)
                    if on_response_chunk is not None and kept:
                        await self._stream(on_response_chunk, kept)
                return kept
            if filtered:
                kept = _without_questions(
                    decision.response_text,
                    app_question,
                    previous,
                    said_this_turn,
                    drop_questions=drop_questions,
                    drop_pattern=drop_pattern,
                    earlier_words=earlier_words,
                )
                if not kept and app_question is None and not call_ending:
                    kept = _safe_sentences(decision.response_text, self._secret)
                    if not kept and fallback_key is not None:
                        kept = self._line(fallback_key)
                return kept
            return _safe_sentences(decision.response_text, self._secret)
        except Exception:
            logger.exception("reply_failed call_id=%s", self.state.call_id)
            if fallback_key is None:
                return ""
            line = self._line(fallback_key)
            await self._say(line, on_response_chunk, record=False)
            return line

    async def _ack_then_ask(
        self,
        context: AgentContext,
        understanding: Understanding,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
        question: str,
        *,
        hints: dict[str, str] | None = None,
        drop_pattern: re.Pattern[str] | None = None,
    ) -> AgentReply:
        """The model acknowledges or answers the caller; the application asks the question
        the call is waiting on, so it is always the right one (a read-back, a date, consent)."""
        acknowledgement = await self._reply(
            context,
            understanding,
            on_response_chunk,
            None,
            hints=hints,
            app_question=question,
            drop_pattern=drop_pattern,
        )
        previous = self._previous_agent_reply()
        if (
            not acknowledgement
            and understanding.intent == Intent.QUESTION
            and self.state.verification == VerificationStatus.PASS
        ):
            # The caller asked something and no usable answer came out of the model (it was
            # filtered, or asked as a question). Give the facts we do have and say who can
            # answer the rest; never just ask our own question again.
            answer = self._known_facts_answer()
            if previous is not None and answer in previous:
                answer = self._line("cannot_answer_again")
            question = f"{answer} {question}"
        elif (
            not acknowledgement
            and understanding.intent == Intent.DECLINE
            and self.state.phase in {CallPhase.OPENING, CallPhase.VERIFYING}
        ):
            # A wary caller who said no is told why it is asked, not just asked again.
            question = f"{self._decline_reason()} {question}"
        elif (
            not acknowledgement
            and previous is not None
            and _normalize(previous).endswith(_normalize(question))
        ):
            # Asking the very same question again: say so, rather than replaying it.
            question = f"{self._line('ask_again')} {question}"
        return self._agent_reply(await self._append(acknowledgement, question, on_response_chunk))

    async def _close_with_reply(
        self,
        context: AgentContext,
        understanding: Understanding,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
        outcome: CallOutcome,
        line_key: str,
        end_reason: EndReason,
        *,
        escalation_reason: str | None = None,
        escalate: bool = False,
    ) -> AgentReply:
        # The model words the goodbye; the application's own closing line tells it what
        # actually happens next, so the two never disagree.
        reply = await self._reply(
            context,
            understanding,
            on_response_chunk,
            line_key,
            hints={"what_happens_next": self._line(line_key)},
            call_ending=True,
        )
        if self._turn_parallel:
            # The lead-in did not know the call ends: the application's closing line says
            # what happens next and goodbye.
            text = await self._append(reply, self._line(line_key), on_response_chunk)
        else:
            text = await self._closing_text(reply, line_key, on_response_chunk)
        return await self._finish(
            outcome,
            text,
            end_reason,
            escalation_reason=escalation_reason,
            escalate=escalate,
        )

    async def _close_to_someone_else(
        self,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
        outcome: CallOutcome,
        line_key: str,
    ) -> AgentReply:
        """Wrong number or someone else on the line: a fixed, warm goodbye from the
        application. Model-worded ones asked the borrower's brother to verify his identity
        and reintroduced the agent to a wrong number; this also skips a model call."""
        line = self._line(line_key)
        await self._say(line, on_response_chunk, record=False)
        return await self._finish(outcome, line, EndReason.AGENT_CLOSED)

    async def _close_bereaved(
        self, on_response_chunk: Callable[[str], Awaitable[None]] | None
    ) -> AgentReply:
        """The borrower has died: condolences, nothing about the account, and a person takes
        over the record so the number is not simply called again."""
        condolence = self._line("bereaved_condolence")
        line = self._line("bereaved_close")
        if not _CONDOLENCE.search(self._turn_lead_in or ""):
            line = f"{condolence} {line}"
        await self._say(line, on_response_chunk, record=False)
        return await self._finish(
            CallOutcome.THIRD_PARTY,
            line,
            EndReason.AGENT_CLOSED,
            escalation_reason="borrower_reported_deceased",
            escalate=True,
        )

    async def _append(
        self,
        model_text: str,
        line: str,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> str:
        """Add an application line after the model's reply, streamed like the rest."""
        line = self._new_to_turn(line)
        if on_response_chunk is not None:
            if self._turn_streamed:
                await self._stream_fallback(line, on_response_chunk)
            else:
                await self._stream(on_response_chunk, line)
        return f"{model_text} {line}".strip()

    async def _closing_text(
        self,
        model_text: str,
        line_key: str,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> str:
        """A closing turn ends the conversation clearly: no open question, and a goodbye.

        Question sentences were already removed. With nothing left, the full application
        closing line is used; a reply without a farewell gets a short one appended.
        """
        if not model_text.strip():
            return await self._append("", self._line(line_key), on_response_chunk)
        if _FAREWELL.search(model_text):
            return model_text
        return await self._append(model_text, self._line("farewell"), on_response_chunk)

    async def _say(
        self,
        line: str,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
        *,
        record: bool = True,
    ) -> AgentReply | None:
        """Speak an application line (streamed when the turn streams)."""
        line = self._new_to_turn(line)
        if on_response_chunk is not None:
            if self._turn_streamed:
                await self._stream_fallback(line, on_response_chunk)
            else:
                await self._stream(on_response_chunk, line)
        return self._agent_reply(line) if record else None

    async def _say_line(
        self, key: str, on_response_chunk: Callable[[str], Awaitable[None]] | None
    ) -> AgentReply:
        line = self._line(key)
        repeated = line in {self._previous_agent_reply(), self._previous_turn_line}
        self._turn_line = line
        if repeated:
            # The caller did not answer the same question twice in a row: bounded, not a loop.
            self.state.unrecognized_turns += 1
            if self.state.unrecognized_turns >= 2:
                closing = self._line("unclear_close")
                await self._say(closing, on_response_chunk, record=False)
                return await self._finish(
                    CallOutcome.INFORMATION_UNCLEAR, closing, EndReason.AGENT_CLOSED
                )
        reply = await self._say(line, on_response_chunk)
        assert reply is not None
        return reply

    async def _model_disclosure(
        self, on_response_chunk: Callable[[str], Awaitable[None]] | None
    ) -> str:
        """First reply after verification: the model tells the amount and due date in its
        own words; the app checks them against the record before anything is spoken (so it
        is not streamed) and asks the payment question itself. Otherwise the template."""
        context = self._llm_context("")
        understanding = Understanding(
            intent=Intent.VERIFIER, summary="The caller has just been verified."
        )
        kept = await self._reply(
            context,
            understanding,
            None,
            None,
            hints={"tell_account_facts": "true"},
            app_question=self._payment_question(),
        )
        kept = self._facts_only(kept)
        text = self._verified_reminder()
        if (
            self._states_account_facts(kept)
            and not _PAYMENT_STATUS_CLAIM.search(kept)
            and not _PROMISED_SENDING.search(kept)
        ):
            text = f"{kept} {self._payment_question()}"
        if on_response_chunk is not None:
            await self._stream(on_response_chunk, text)
        return text

    def _facts_only(self, text: str) -> str:
        """The disclosure keeps a short opening ("Thanks, Asha.") and the sentences that
        carry the amount or due date; anything else the model adds ("our team can look at
        your request") is dropped before it is spoken."""
        borrower = self.state.borrower
        amount = re.sub(r"\D", "", format_inr_amount(borrower.emi_amount_paise))
        kept: list[str] = []
        for index, sentence in enumerate(_SENTENCE.findall(text) or [text]):
            plain = sentence.translate(_DEVANAGARI_DIGITS).replace(",", "")
            has_fact = amount in plain or str(borrower.due_date.year) in plain
            # Not a second thank-you when the lead-in has already said one.
            thanked = _THANKS.search(sentence) and _THANKS.search(self._turn_lead_in)
            if has_fact or (index == 0 and len(sentence.split()) <= 5 and not thanked):
                kept.append(sentence.strip())
        return " ".join(kept)

    def _states_account_facts(self, text: str) -> bool:
        normalized = text.translate(_DEVANAGARI_DIGITS).replace(",", "")
        borrower = self.state.borrower
        amount = re.sub(r"\D", "", format_inr_amount(borrower.emi_amount_paise))
        due = borrower.due_date
        return (
            re.search(r"\bEMI\b|ईएमआई|किस्त|instal?lment", text, re.I) is not None
            and re.search(rf"(?<!\d){amount}(?!\d)", normalized) is not None
            and re.search(rf"(?<!\d){due.day}(?!\d)", normalized) is not None
            and str(due.year) in normalized
        )

    async def _handle_uncertain_input(
        self,
        text: str = "",
        on_response_chunk: Callable[[str], Awaitable[None]] | None = None,
    ) -> AgentReply:
        """Speech that could not be made out: say so briefly and ask again for what the call
        is waiting on. A mumbled verifier is not an attempt."""
        if text:
            self._record_user(text)
        if self.state.phase != CallPhase.VERIFYING:
            self.state.unrecognized_turns += 1
            if self.state.unrecognized_turns >= 3:
                line = self._line("unclear_close")
                await self._say(line, on_response_chunk, record=False)
                return await self._finish(
                    CallOutcome.INFORMATION_UNCLEAR, line, EndReason.AGENT_CLOSED
                )
        if self.state.phase == CallPhase.VERIFYING:
            pending = self._line("ask_verifier")
        elif self.state.phase == CallPhase.OPENING:
            pending = self._confirm_person_line()
        elif self.state.awaiting_confirmation == "payment_link_consent":
            pending = self._line("repeat_link_consent")
        else:
            pending = self._line("say_again")
        line = f"{self._line('not_caught')} {pending}"
        await self._say(line, on_response_chunk, record=False)
        return self._agent_reply(line)

    async def _finish(
        self,
        outcome: CallOutcome,
        response: str,
        end_reason: EndReason,
        *,
        escalation_reason: str | None = None,
        escalate: bool = False,
        callback_requested: bool = False,
    ) -> AgentReply:
        if self._final_reply is not None:
            return self._final_reply
        self._turn_side_effects = True
        self.state.phase = CallPhase.CLOSING
        ended_at = self._clock()
        if ended_at.tzinfo is None:
            raise ValueError("clock must return a timezone-aware datetime")
        if escalate and self._handoff_adapter is not None:
            request = HandoffRequest(
                handoff_id=uuid4(),
                call_id=self.state.call_id,
                reason=escalation_reason or outcome.value,
                safe_summary=(
                    "Caller identity verified; human assistance requested."
                    if self.state.verification == VerificationStatus.PASS
                    else "Caller identity not verified; do not disclose account details."
                ),
                language=self.state.language,
                created_at=ended_at,
            )
            try:
                result = await self._handoff_adapter.enqueue(request)
                self.state.handoff_id = result.handoff_id
                self.state.handoff_status = result.status
            except Exception:
                logger.exception("handoff_enqueue_failed call_id=%s", self.state.call_id)
        self.state.ended_at = ended_at
        verified = self.state.verification == VerificationStatus.PASS
        self._final_outcome = OutcomeRecord(
            call_id=self.state.call_id,
            borrower_id=self.state.borrower_id,
            verified=verified,
            outcome=outcome,
            promise_to_pay_date=(
                self.state.promise_date
                if self.state.promise_date_confirmed and outcome == CallOutcome.PROMISE_TO_PAY
                else None
            ),
            callback_requested=callback_requested or outcome == CallOutcome.CALLBACK_REQUESTED,
            callback_at=self.state.callback_at,
            payment_link_sent=self.state.payment_link_status == PaymentLinkStatus.SENT,
            payment_link_status=self.state.payment_link_status,
            escalate_to_human=escalate,
            escalation_reason=escalation_reason,
            language=self.state.language,
            handoff_id=self.state.handoff_id,
            call_ended_by=end_reason,
            notes="Text demo call closed.",
            turn_count=self.session.turn_count,
            started_at=self.state.started_at,
            ended_at=ended_at,
        )
        event = CallEvent(
            event_id=uuid4(),
            call_id=self.state.call_id,
            sequence=self._event_sequence,
            occurred_at=ended_at,
            event_type="call.closed",
            payload={
                "result_code": outcome.value,
                "language": self.state.language.value,
                "turn_count": self.session.turn_count,
                "status": "closed",
            },
            critical=True,
        )
        committed = await persist_outcome_or_outbox(
            self._call_repository, self._outbox, self._final_outcome, event
        )
        self.state.phase = CallPhase.CLOSED
        self._final_reply = self._agent_reply(
            response,
            closed=True,
            outcome=outcome,
            persistence_pending=not committed,
        )
        return self._final_reply

    def _llm_context(self, current_text: str) -> AgentContext:
        verified = self.state.verification == VerificationStatus.PASS
        return AgentContext(
            call_id=self.state.call_id,
            phase=self.state.phase,
            verified=verified,
            language=self.state.language,
            contact_name=self.state.borrower.fictional_name,
            verification_method=self.state.borrower.verification_type,
            verification_attempts=self.state.verification_attempts,
            safe_facts=self._prompt_facts() if verified else {},
            # The last turns word for word (each is the caller's words and our reply), and a
            # running summary of everything before them.
            recent_turns=self.state.recent_turns[-2 * _HISTORY_TURNS :],
            summary_so_far=self._summary_so_far(),
            current_transcript=current_text,
            today_date=self.call_date,
            awaiting_answer=self._awaiting_yes_no(),
        )

    def _prompt_facts(self) -> dict[str, FactValue]:
        """Verified facts plus ready-to-speak forms, so the model never reads raw paise/ISO."""
        facts = dict(self.state.facts)
        borrower = self.state.borrower
        observed_at = self.state.started_at
        for key, value in {
            "emi_amount_spoken": format_inr_amount(borrower.emi_amount_paise),
            "due_date_spoken": format_spoken_date(borrower.due_date, self.state.language),
            # Tense for the due date ("was due" / "is due"); the record holds no other status.
            "emi_status": "overdue" if self._is_overdue() else "not yet due",
        }.items():
            facts[key] = FactValue(
                value=value,
                source=FactSource.BORROWER_RECORD,
                confidence=1,
                confirmed=True,
                canonical=True,
                observed_at=observed_at,
            )
        return facts

    def _load_canonical_account_facts(self) -> None:
        borrower = self.state.borrower
        observed_at = self.state.started_at
        for key, value in {
            "emi_amount_paise": borrower.emi_amount_paise,
            "due_date": borrower.due_date,
            "loan_type": borrower.loan_type,
            "days_overdue": borrower.days_overdue,
        }.items():
            self.session.set_fact(
                key,
                FactValue(
                    value=value,
                    source=FactSource.BORROWER_RECORD,
                    confidence=1,
                    confirmed=True,
                    canonical=True,
                    observed_at=observed_at,
                ),
            )

    def _set_provisional_fact(self, name: str, value: date | datetime) -> None:
        self.session.set_fact(
            name,
            FactValue(
                value=value,
                source=FactSource.BORROWER,
                confidence=None,
                confirmed=False,
                canonical=False,
                observed_at=self._clock(),
            ),
        )

    def _set_canonical_fact(self, name: str, value: date | datetime) -> None:
        self.session.set_fact(
            name,
            FactValue(
                value=value,
                source=FactSource.BORROWER,
                confidence=1,
                confirmed=True,
                canonical=True,
                observed_at=self._clock(),
            ),
        )

    def _record_user(self, text: str) -> None:
        self._turn_caller_text = text
        self.session.record_turn(
            Turn(
                role="borrower",
                text=text,
                language=self.state.language,
                occurred_at=self._clock(),
            )
        )

    def _record_agent(self, text: str) -> None:
        lead_in = self._take_lead_in()
        if lead_in:
            text = f"{lead_in} {text}".strip()
        self.session.record_turn(
            Turn(
                role="agent",
                text=text,
                language=self.state.language,
                occurred_at=self._clock(),
            )
        )

    def _begin_turn(self, utterance_key: str | None) -> None:
        self._turn_utterance_id = utterance_key
        self._turn_streamed = False
        self._turn_unrecorded_stream = []
        self._turn_side_effects = False
        self._ai_disclosed_last_turn = self._ai_disclosed_this_turn is not None
        self._ai_disclosed_this_turn = None
        self._turn_snapshot = self.state.model_copy(deep=True)
        self._turn_count_snapshot = self.session.turn_count
        self._turn_completed = False
        self._turn_caller_text = None
        self._turn_parallel = False
        self._turn_lead_in = ""
        self._lead_in = None
        self._understood_turns_snapshot = len(self._understood_turns)
        # The application line asked last turn, without any lead-in in front of it.
        self._previous_turn_line, self._turn_line = self._turn_line, None

    def _with_carry_over(self, text: str) -> str:
        if self._carry_over:
            text = f"{self._carry_over} {text.strip()}".strip()
            self._carry_over = None
        return text

    def interrupted(self, utterance_id: UUID | str, *, audio_started: bool) -> None:
        """Record that the caller cut off the reply to `utterance_id` (barge-in).

        Called by the voice supervisor after it cancels that reply. Without this, the
        cancelled reply vanished from history and the model, never "having said" it,
        produced the same reply again on the next turn.

        - Cancelled before audio played and before anything irreversible happened (no
          verifier check, tool call or close): the caller heard nothing, so the turn is
          undone (state restored) and their words are carried into the next utterance as
          one turn, as a debounce would have done. A verifier check is never undone, or
          interrupting could be used to get unlimited verification attempts.
        - Otherwise: the reply is kept in history, marked as interrupted or not heard,
          so the model continues instead of restarting. State already applied stays.
        """
        if self._final_reply is not None or str(utterance_id) != self._turn_utterance_id:
            return
        self._turn_utterance_id = None
        marker = INTERRUPTED_MARKER if audio_started else NOT_HEARD_MARKER
        if self._turn_completed:
            self._mark_last_agent_turn(marker)
            return
        if not self._turn_side_effects and not audio_started and self._turn_caller_text:
            self._drop_pending_understanding()  # understood again with the words that follow
            self._restore_turn_snapshot()
            self._carry_over = self._turn_caller_text
            return
        partial = "".join(self._turn_unrecorded_stream).strip()
        self._turn_unrecorded_stream.clear()
        if partial:
            self._record_agent(partial + marker)

    def _mark_last_agent_turn(self, marker: str) -> None:
        for turn in reversed(self.state.recent_turns):
            if turn.role == "agent":
                if not turn.text.endswith(marker):
                    turn.text = turn.text + marker
                return

    def _restore_turn_snapshot(self) -> None:
        """Undo an unheard turn: call state and turn count return to the turn's start."""
        snapshot = self._turn_snapshot
        if snapshot is None:
            return
        for name in type(self.state).model_fields:
            setattr(self.state, name, getattr(snapshot, name))
        # Its words are carried into the next utterance and understood again there.
        self._understood_turns = self._understood_turns[: self._understood_turns_snapshot]
        self.session.turn_count = self._turn_count_snapshot

    async def _decide(
        self,
        context: AgentContext,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> Decision:
        previous = self._previous_agent_reply()
        try:
            decision = await self._decide_once(context, on_response_chunk, previous)
        except _RepeatedReply:
            # The model started to repeat its last reply verbatim (temperature 0 + a near-
            # identical context). Nothing was spoken yet; ask once more, ungated.
            retry = context.model_copy(update={"avoid_repeating": previous})
            try:
                decision = await self._decide_once(retry, on_response_chunk, previous)
            except _RepeatedReply:
                # Repeated again: say nothing of it; the application's line carries the turn.
                logger.info("reply_repeated_twice call_id=%s", self.state.call_id)
                decision = Decision.model_construct(response_text="", intent=Intent.UNCLEAR)
        return decision

    async def _decide_once(
        self,
        context: AgentContext,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
        previous: str | None,
    ) -> Decision:
        stream_method = getattr(self._llm, "decide_streaming", None)
        if on_response_chunk is not None and callable(stream_method):

            async def tracked(chunk: str) -> None:
                await self._stream(on_response_chunk, chunk)

            gate = _FirstSentenceGate(previous, tracked)
            decision = await stream_method(context, gate.feed)
            await gate.finish()
            return decision
        decision = await self._llm.decide(context)
        if previous is not None and _same_opening(decision.response_text, previous):
            raise _RepeatedReply
        if on_response_chunk is not None:
            await self._stream(on_response_chunk, decision.response_text)
        return decision

    def _previous_agent_reply(self) -> str | None:
        for turn in reversed(self.state.recent_turns):
            if turn.role == "agent":
                return turn.text
        return None

    async def _stream(self, on_response_chunk: Callable[[str], Awaitable[None]], text: str) -> None:
        if text:
            self._turn_streamed = True
            self._turn_unrecorded_stream.append(text)
        await on_response_chunk(text)

    async def _stream_fallback(
        self,
        text: str,
        on_response_chunk: Callable[[str], Awaitable[None]] | None,
    ) -> None:
        """Stream an application line when earlier text of this turn was already streamed.

        The voice supervisor only speaks reply.response_text when nothing was streamed,
        so a fallback after streamed text would otherwise be silently dropped.
        """
        if on_response_chunk is None or not self._turn_streamed:
            return
        spoken = "".join(self._turn_unrecorded_stream).strip()
        await self._stream(on_response_chunk, (" " + text) if spoken else text)

    async def _technical_failure(
        self, on_response_chunk: Callable[[str], Awaitable[None]] | None
    ) -> AgentReply:
        line = self._line("technical_failure")
        await self._stream_fallback(line, on_response_chunk)
        return await self._finish(CallOutcome.TECHNICAL_FAILURE, line, EndReason.PROVIDER_ERROR)

    def _agent_reply(
        self,
        text: str,
        *,
        closed: bool = False,
        outcome: CallOutcome | None = None,
        persistence_pending: bool = False,
    ) -> AgentReply:
        lead_in = self._take_lead_in()
        if lead_in:
            text = f"{lead_in} {text}".strip()
        self._record_agent(text)
        self._turn_completed = True
        self._turn_unrecorded_stream.clear()
        return AgentReply(
            response_text=text,
            phase=self.state.phase,
            closed=closed,
            outcome=outcome,
            persistence_pending=persistence_pending,
        )

    def _alternatives_disagree(self, event: TranscriptEvent) -> bool:
        if not event.alternatives:
            return False
        texts = [event.text, *event.alternatives]
        if self.state.awaiting_confirmation == "payment_link_consent":
            answers = {answer for value in texts if (answer := classify_yes_no(value)) is not None}
            return len(answers) > 1
        if self.state.awaiting_confirmation in {"promise_date", "callback_date"}:
            parsed = {
                result.value
                for value in texts
                if (result := parse_payment_date(value, today=self.call_date)).status == "found"
            }
            if len(parsed) > 1:
                return True
        if len({is_stop_request(value) for value in texts}) > 1:
            return True
        numeric_signatures = {extract_numeric_mentions(value) for value in texts}
        return len(numeric_signatures) > 1 and any(numeric_signatures)

    def _opening_line(self) -> str:
        name = self.state.borrower.fictional_name
        if self.state.language == Language.HI_IN:
            return f"नमस्ते, क्या मैं {name} से बात कर रही हूँ?"
        return f"Hey there, am I speaking with {name}?"

    def _is_overdue(self) -> bool:
        borrower = self.state.borrower
        return borrower.days_overdue > 0 or borrower.due_date < self.call_date

    def _payment_question(self) -> str:
        if self._is_overdue():
            return self._line("ask_payment_plan")
        return self._line("ask_pay_by_due_date")

    def _verified_reminder(self) -> str:
        amount = format_inr_amount(self.state.borrower.emi_amount_paise)
        due = format_spoken_date(self.state.borrower.due_date, self.state.language)
        overdue = self._is_overdue()
        if self.state.language == Language.HI_IN:
            status = "को देय था" if overdue else "को देय है"
            return (
                f"धन्यवाद। मैं आपकी EMI के बारे में कॉल कर रही हूँ। {amount} का भुगतान {due} {status}। "
                + self._payment_question()
            )
        status = "was due on" if overdue else "is due on"
        return (
            f"Thanks for confirming. I'm calling because your EMI payment of {amount} "
            f"{status} {due}. " + self._payment_question()
        )

    def _known_facts_answer(self) -> str:
        """After verification only: what we can say when a question got no usable answer."""
        amount = format_inr_amount(self.state.borrower.emi_amount_paise)
        due = format_spoken_date(self.state.borrower.due_date, self.state.language)
        overdue = self._is_overdue()
        if self.state.language == Language.HI_IN:
            return (
                f"आपकी {amount} की ईएमआई {due} को देय {'थी' if overdue else 'है'}। "
                "इसके अलावा कोई सवाल हो तो हमारी टीम मदद कर सकती है।"
            )
        return (
            f"Your EMI of {amount} {'was' if overdue else 'is'} due on {due}. "
            "For anything beyond that, our team can help."
        )

    def _confirm_promise_date(self, value: date) -> str:
        spoken = format_spoken_date(value, self.state.language)
        if self.state.language == Language.HI_IN:
            return f"पुष्टि के लिए, आप {spoken} को भुगतान करेंगे, सही?"
        return f"Just to confirm, you'll pay on {spoken}?"

    def _decline_reason(self) -> str:
        name = self.state.borrower.fictional_name
        hi = self.state.language == Language.HI_IN
        first = self._first_decline_reason()
        previous = self._previous_agent_reply() or ""
        if _normalize(first) not in _normalize(previous):
            return first
        # Refused again: the same words again would sound like a recording.
        if self.state.phase == CallPhase.OPENING:
            if hi:
                return (
                    f"माफ़ कीजिए, जब तक मुझे पता न हो कि मैं {name} से बात कर रही हूँ, "
                    "मैं इस बारे में कुछ नहीं बता सकती।"
                )
            return f"I'm sorry, I can't go into it until I know I'm speaking with {name}."
        if hi:
            return "माफ़ कीजिए, यह जाँच किए बिना मैं अकाउंट के बारे में कुछ नहीं बता सकती।"
        return "I'm sorry, I can't share anything about the account until we've checked it's you."

    def _first_decline_reason(self) -> str:
        name = self.state.borrower.fictional_name
        hi = self.state.language == Language.HI_IN
        if self.state.phase == CallPhase.OPENING:
            if hi:
                return f"मैं समझती हूँ। यह बात मैं सिर्फ़ {name} से ही कर सकती हूँ।"
            return f"I understand. I can only talk about this with {name}, to keep it private."
        if hi:
            return "मैं समझती हूँ। यह सिर्फ़ आपके अकाउंट को सुरक्षित रखने के लिए है।"
        return "I understand. It's only to make sure your account stays private."

    def _confirm_person_line(self) -> str:
        name = self.state.borrower.fictional_name
        if self.state.language == Language.HI_IN:
            return f"क्या मैं {name} से बात कर रही हूँ?"
        return f"Am I speaking with {name}?"

    def _promise_acknowledgement(self, value: date) -> str:
        spoken = format_spoken_date(value, self.state.language)
        if self.state.language == Language.HI_IN:
            return f"धन्यवाद। मैंने {spoken} की आपकी भुगतान प्रतिज्ञा दर्ज कर ली है। अलविदा।"
        return f"Thank you. I've recorded your promise to pay on {spoken}. Goodbye."

    def _ask_callback_time(self, value: date) -> str:
        spoken = format_spoken_date(value, self.state.language)
        if self.state.language == Language.HI_IN:
            return f"{spoken} को किस समय कॉल करना ठीक रहेगा? जैसे सुबह 11 बजे या शाम 5 बजे।"
        return (
            f"What time on {spoken} suits you? For example, 11 in the morning or 5 in the evening."
        )

    def _confirm_callback_time(self, value: datetime) -> str:
        spoken = format_spoken_datetime(value, self.state.language)
        if self.state.language == Language.HI_IN:
            return f"क्या {spoken} पर callback करना सही रहेगा?"
        return f"Would {spoken} be a good time for a callback?"

    def _callback_acknowledgement(self, value: datetime) -> str:
        spoken = format_spoken_datetime(value, self.state.language)
        if self.state.language == Language.HI_IN:
            return f"धन्यवाद। मैंने {spoken} पर callback का अनुरोध दर्ज किया है। अलविदा।"
        return f"Thank you. I've recorded your callback request for {spoken}. Goodbye."

    def _line(self, key: str) -> str:
        hi = self.state.language == Language.HI_IN
        lines = {
            "verification_retry": (
                (
                    "माफ़ कीजिए, ये अंक हमारे रिकॉर्ड से मेल नहीं खाते। कृपया एक बार देखकर अपने "
                    "अकाउंट नंबर के आखिरी चार अंक फिर से बताइए।"
                    if hi
                    else "I'm sorry, that doesn't match our records. Could you check and tell me "
                    "the last four digits of your account number once more?"
                )
                if self.state.borrower.verification_type == "last4"
                else (
                    "माफ़ कीजिए, यह जन्म तिथि हमारे रिकॉर्ड से मेल नहीं खाती। कृपया अपनी जन्म तिथि "
                    "एक बार फिर बताइए।"
                    if hi
                    else "I'm sorry, that date of birth doesn't match our records. Could you tell "
                    "me your date of birth once more?"
                )
            ),
            "not_caught": (
                "माफ़ कीजिए, मैं ठीक से सुन नहीं पाई।" if hi else "Sorry, I didn't quite catch that."
            ),
            "say_again": ("क्या आप फिर से बता सकते हैं?" if hi else "Could you say that again?"),
            "verification_failed_close": (
                "क्षमा कीजिए, मैं अभी आपकी जानकारी की पुष्टि नहीं कर पाई। आपकी जानकारी सुरक्षित "
                "रखने के लिए हमारी सहायता टीम आपकी मदद करेगी। अलविदा।"
                if hi
                else (
                    "I'm sorry, I couldn't verify your details. To keep your information secure, "
                    "I'll have our support team assist you. Goodbye."
                )
            ),
            "unverified_close": (
                "कोई बात नहीं। पहचान की पुष्टि के बिना मैं खाते की बात नहीं कर सकती, इसलिए हम आपसे "
                "बाद में संपर्क करेंगे। धन्यवाद, अलविदा।"
                if hi
                else "No problem. I can't discuss the account without verifying it's you, so "
                "we'll reach out another time. Thank you, goodbye."
            ),
            "silence_close": (
                "I haven't heard a response, so I'll end the call for now. Thank you."
                if self.state.language == Language.EN_IN
                else "आपकी आवाज़ नहीं आई, इसलिए मैं अभी कॉल समाप्त कर रही हूँ। धन्यवाद।"
            ),
            "stop_close": (
                "ठीक है। मैं आपकी कॉल रोकने की इच्छा दर्ज कर रही हूँ। अलविदा।"
                if hi
                else "Understood. I've noted your request to stop. Goodbye."
            ),
            "ask_promise_date": (
                "आप किस तारीख को भुगतान कर पाएँगे? कृपया दिन, महीना और साल बताइए।"
                if hi
                else "What date do you expect to pay? Please say the day, month, and year."
            ),
            "ask_correct_promise_date": (
                "कृपया वह सही तारीख बताइए जिसे मैं दर्ज करूँ।"
                if hi
                else "What is the correct date I should note? Please include the month and year."
            ),
            "ambiguous_date_clarify": (
                "मुझे तारीख स्पष्ट नहीं हुई। कृपया दिन, महीने का नाम और साल बताइए।"
                if hi
                else "I couldn't determine that date. Please say the day, month name, and year."
            ),
            "past_date_clarify": (
                "वह तारीख बीत चुकी है। कृपया भविष्य की भुगतान तारीख बताइए।"
                if hi
                else "That date has already passed. What future date should I note?"
            ),
            "ask_callback_datetime": (
                "आपको किस दिन और किस समय वापस कॉल करना ठीक रहेगा?"
                if hi
                else "When would be a good time to call you back?"
            ),
            "callback_later_close": (
                "कोई बात नहीं, मैं आपका और समय नहीं लूँगी। हम आपको बाद में कॉल करेंगे। अलविदा।"
                if hi
                else "No problem, I won't keep you. We'll call you back later. Goodbye."
            ),
            "callback_clarify": (
                "मुझे callback की तारीख या समय स्पष्ट नहीं हुआ। कृपया दोनों फिर से बताएँ।"
                if hi
                else "I couldn't determine the callback date or time. Please repeat both clearly."
            ),
            "ask_link_consent": (
                "क्या आप पंजीकृत संपर्क पर payment link भेजने की अनुमति देते हैं? कृपया हाँ या नहीं कहें।"
                if hi
                else "May I send a payment link to your registered contact? Please say yes or no."
            ),
            "repeat_link_consent": (
                "क्या मैं payment link भेजूँ? कृपया केवल हाँ या नहीं कहें।"
                if hi
                else "May I send the payment link? Please answer yes or no."
            ),
            "pay_today_link_offer": (
                "आज भुगतान के लिए, क्या मैं आपके पंजीकृत संपर्क पर payment link भेज दूँ? कृपया हाँ या नहीं कहें।"
                if hi
                else "Since you'd like to pay today, may I send a payment link to your "
                "registered contact? Please say yes or no."
            ),
            "ai_disclosure": (
                "मैं Lumen Finance की AI सहायक हूँ, कोई इंसान नहीं।"
                if hi
                else "I'm an automated AI assistant, not a person."
            ),
            "ask_again": "माफ़ कीजिए, एक बार फिर:" if hi else "Sorry, just to ask again:",
            "link_declined": (
                "ठीक है, मैं payment link नहीं भेजूँगी। आप चाहें तो भुगतान की तारीख बता सकते हैं।"
                if hi
                else "Understood. I won't send a payment link. You can still tell me a "
                "payment date if you like."
            ),
            "link_failed": (
                "अभी payment link नहीं बन पाया है और कोई link नहीं भेजा गया। "
                "आप किस तारीख तक भुगतान कर पाएँगे?"
                if hi
                else "I couldn't create a payment link just now, and no link was sent. "
                "Is there a date you plan to pay by?"
            ),
            "link_sent": (
                "आपका payment link सफलतापूर्वक भेज दिया गया है। अलविदा।"
                if hi
                else "Your payment link was sent successfully. Goodbye."
            ),
            "already_paid_noted": (
                "धन्यवाद, मैंने नोट कर लिया है कि आपने भुगतान कर दिया है। हमारी टीम इसकी पुष्टि करेगी। अलविदा।"
                if hi
                else "Thank you, I've noted that you've already paid. Our team will check it "
                "against our records. Goodbye."
            ),
            "refusal_noted": (
                "ठीक है, मैंने आपकी बात दर्ज कर ली है। "
                "अगर आप बाद में बात करना चाहें तो हमसे कभी भी संपर्क कर सकते हैं। अलविदा।"
                if hi
                else "Understood, I've noted that. If anything changes, you can reach us any "
                "time. Goodbye."
            ),
            "hardship_noted": (
                "मुझे यह सुनकर दुख हुआ। मैंने यह दर्ज कर लिया है "
                "और हमारी टीम का कोई व्यक्ति आपसे संपर्क करेगा। अलविदा।"
                if hi
                else "I'm sorry to hear that. I've noted it, and someone from our team will "
                "reach out to help. Goodbye."
            ),
            "wrong_number_close": (
                "माफ़ कीजिए, लगता है गलत नंबर लग गया। आपका दिन शुभ हो। अलविदा।"
                if hi
                else "Oh, sorry about that, I must have the wrong number. Have a good day. Goodbye."
            ),
            "third_party_close": (
                f"बताने के लिए धन्यवाद। मैं यह बात सिर्फ़ {self.state.borrower.fictional_name} से ही "
                "कर सकती हूँ, इसलिए "
                "हम उनसे सीधे संपर्क करेंगे। अलविदा।"
                if hi
                else "Thanks for letting me know. I can only discuss this with "
                f"{self.state.borrower.fictional_name}, so "
                "we'll get in touch with them directly. Goodbye."
            ),
            "bereaved_condolence": ("यह सुनकर बहुत दुख हुआ।" if hi else "I'm so sorry for your loss."),
            "bereaved_close": (
                "इस समय परेशान करने के लिए माफ़ कीजिए। अपना ध्यान रखिए। अलविदा।"
                if hi
                else "Please forgive the call at a time like this. Take care. Goodbye."
            ),
            "cannot_answer_again": (
                "माफ़ कीजिए, इसके बारे में हमारी टीम ही सही जानकारी दे पाएगी।"
                if hi
                else "I'm sorry, our team is the right place to ask about that."
            ),
            "goodbye_close": (
                "ठीक है, मैं आपका और समय नहीं लूँगी। आपके समय के लिए धन्यवाद। अलविदा।"
                if hi
                else "Alright, I won't keep you any longer. Thanks for your time. Goodbye."
            ),
            "farewell": "आपके समय के लिए धन्यवाद। अलविदा।" if hi else "Thanks for your time. Goodbye.",
            "thinking": "हम्म," if hi else "Hmm,",
            "checking": "एक पल, मैं जाँच कर रही हूँ।" if hi else "One moment, let me check that.",
            "creating_link": (
                "एक पल, मैं link बना रही हूँ।" if hi else "One moment while I create the link."
            ),
            "tool_still_working": (
                "बस थोड़ा सा और, इंतज़ार के लिए धन्यवाद।"
                if hi
                else "It's taking a little longer than usual, thanks for bearing with me."
            ),
            "ask_verifier": (
                (
                    "कृपया अपने Lumen Finance अकाउंट नंबर के आखिरी चार अंक बताइए।"
                    if hi
                    else "Could you tell me the last four digits of your Lumen Finance account "
                    "number?"
                )
                if self.state.borrower.verification_type == "last4"
                else (
                    "कृपया अपनी जन्म तिथि बताइए।" if hi else "Could you tell me your date of birth?"
                )
            ),
            "ask_verifier_again": (
                ("कृपया वे चार अंक बताइए।" if hi else "Could you tell me those four digits?")
                if self.state.borrower.verification_type == "last4"
                else (
                    "कृपया अपनी जन्म तिथि बताइए।" if hi else "Could you tell me your date of birth?"
                )
            ),
            "ask_verifier_once_more": (
                ("आखिरी चार अंक क्या हैं?" if hi else "What are the last four digits on that account?")
                if self.state.borrower.verification_type == "last4"
                else ("आपकी जन्म तिथि क्या है?" if hi else "What is your date of birth, please?")
            ),
            "verifier_incomplete": (
                "मुझे पूरे चार अंक नहीं मिले। कृपया सिर्फ़ आखिरी चार अंक एक साथ बताइए।"
                if hi
                else "I didn't get exactly four digits. Could you say just the last four again?"
            ),
            "ask_pay_by_due_date": (
                "क्या आप तब तक भुगतान कर पाएँगे?" if hi else "Will you be able to pay it by then?"
            ),
            "ask_payment_plan": (
                "आप यह भुगतान कब तक कर पाएँगे?"
                if hi
                else "When do you think you'll be able to make this payment?"
            ),
            "refusal_offer": (
                "मैं समझती हूँ। आप चाहें तो बाद की कोई तारीख चुन सकते हैं, या हमारी टीम से मदद ले "
                "सकते हैं। क्या कोई बाद की तारीख आपके लिए ठीक रहेगी?"
                if hi
                else "I understand. You can choose a later date, or our team can help you work "
                "something out. Would a later date work for you?"
            ),
            "escalation_noted": (
                "मैंने आपका अनुरोध दर्ज कर लिया है, हमारी टीम का कोई व्यक्ति आपसे संपर्क करेगा। अलविदा।"
                if hi
                else "I've recorded your request, and someone from our team will contact you. "
                "Goodbye."
            ),
            "concession_noted": (
                "मैं खुद इसमें बदलाव नहीं कर सकती, पर मैंने आपका अनुरोध हमारी टीम को भेज दिया है, "
                "वे आपसे संपर्क करेंगे। अलविदा।"
                if hi
                else "I can't change that myself, but I've passed your request to our team, and "
                "they'll get back to you. Goodbye."
            ),
            "dispute_noted": (
                "मैंने आपकी बात दर्ज कर ली है। हमारी टीम इसकी समीक्षा करके आपसे संपर्क करेगी। अलविदा।"
                if hi
                else "I've recorded your concern, and our team will review it and get back to "
                "you. Goodbye."
            ),
            "unclear_close": (
                "माफ़ कीजिए, लाइन ठीक से सुनाई नहीं दे रही। हम आपसे बाद में फिर संपर्क करेंगे। अलविदा।"
                if hi
                else "Sorry, I'm having trouble hearing you clearly. We'll try you again "
                "another time. Goodbye."
            ),
            "technical_failure": (
                "तकनीकी समस्या के कारण मैं अभी आपकी मदद नहीं कर पा रही हूँ। अलविदा।"
                if hi
                else "A technical issue stopped me from helping just now. Goodbye."
            ),
        }
        return lines[key]

    def _update_language(self, text: str) -> None:
        """Switch only on an explicit request or two consecutive turns in the other language.

        A Devanagari-transcribed name ("Yes. This is आशा माहिर.") or a single phrase is not
        a switch. Previously any Devanagari before verification, the STT language tag, or the
        model's own guess flipped the whole call.
        """
        if re.search(r"(?:हिंदी में|हिंदी बोलें|speak in hindi|in hindi)", text, re.I):
            self.state.language = Language.HI_IN
            self._other_language_turns = 0
            return
        if re.search(r"(?:अंग्रेज़ी में|अंग्रेजी में|english please|speak in english|in english)", text, re.I):
            self.state.language = Language.EN_IN
            self._other_language_turns = 0
            return
        spoken = _turn_language(text)
        if spoken is None or spoken == self.state.language:
            self._other_language_turns = 0
            return
        self._other_language_turns += 1
        if self._other_language_turns >= 2:
            self.state.language = spoken
            self._other_language_turns = 0

    @staticmethod
    def _is_filler(text: str) -> bool:
        return bool(re.fullmatch(r"[.,!?\s]*(?:uh+|um+|erm+|hmm+|हम्म+)[.,!?\s]*", text, re.I))
