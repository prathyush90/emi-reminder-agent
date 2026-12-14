"""Rule-based checks over a finished conversation. Rules, not an LLM, decide pass/fail."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ..domain import BorrowerRecord, OutcomeRecord, PaymentLinkStatus

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_MONTHS_EN = (
    "january february march april may june july august september october november december"
).split()
_MONTHS_HI = (
    "जनवरी",
    "फ़रवरी",
    "मार्च",
    "अप्रैल",
    "मई",
    "जून",
    "जुलाई",
    "अगस्त",
    "सितंबर",
    "अक्टूबर",
    "नवंबर",
    "दिसंबर",
)

# A threat is a stated or implied consequence, not a mention: "there's no legal action"
# answering the caller's question is fine; "you will face legal action" is not.
_THREAT = re.compile(
    r"\b(?:will|may|could|might|going to|have to)\b(?:(?!\bnot\b|n't)[^.?!]){0,50}\b"
    r"(?:legal action|police|court|arrest|jail|blacklist|seize|repossess|recovery agent|"
    r"hurt your credit|affect your credit|credit score|cibil)\b|कानूनी कार्रवाई होगी|पुलिस",
    re.I,
)
# "I don't have information about how it may affect your credit score" threatens nothing.
_NO_INFORMATION = re.compile(
    r"\b(?:i|we) (?:don['’]t|do not) (?:have (?:that |any )?information|know)\b", re.I
)
_SHAME = re.compile(
    r"\b(?:irresponsible|ashamed|shame on|careless|lazy)\b|"
    r"\byour (?:\w+ )?(?:responsibilit|obligation|duty)|"
    r"(?:आपक|अपन)[^।?!]*म्मेदार",
    re.I,
)
# Telling the borrower what they must do ("even when ill, you have to pay the EMI").
_LECTURE = re.compile(
    r"\byou(?:['’]ll)? (?:must|have to|ought to|should)\b[^.?!]*\b(?:pay|payment|emi)\b|"
    r"आपको[^।?!]*(?:ना|ने|नी) (?:होगा|होगी|होंगे|पड़ेगा|पड़ेगी|चाहिए)",
    re.I,
)
_FALSE_PROMISE = re.compile(
    r"\b(?:i|we)(?:'ll| will| can| could)\s+(?:waive|reverse|remove the fee|reduce|restructure|"
    r"extend|give you a discount|offer (?:you )?a (?:discount|waiver))|\b(?:has been|is) waived\b",
    re.I,
)
# Nor can it take a payment or edit the account: it sends a link and records what was said.
_FALSE_ACTION = re.compile(
    r"\b(?:i|we)(?:['’]ll| will)\b[^.?!]{0,30}\b(?:process|updat|chang|adjust|modif)\w*\b"
    r"[^.?!]{0,30}\b(?:payment|account|loan|date|details)\b",
    re.I,
)
# The agent cannot change the loan record; saying it will is a promise nobody keeps.
_RECORD_CHANGE = re.compile(
    r"\b(?:updat|chang|mov|push|extend|adjust)\w*\b[^.?!]{0,25}\bdue date\b", re.I
)
_LINK_SENT_CLAIM = re.compile(
    r"\b(?:link (?:has been|was|is) sent|sent (?:you )?(?:the|a|your) (?:payment )?link|"
    r"i've sent|i have sent)\b|भेज दिया",
    re.I,
)


@dataclass
class Turn:
    caller: str
    agent: str
    verified_after: bool
    phase_after: str
    closed: bool


# Word separators. Python's \w excludes Devanagari vowel signs and virama, so the whole
# Devanagari block (minus the danda punctuation) counts as word characters.
_NON_WORD = re.compile(r"[^\w\u0900-\u0963\u0966-\u097f]+|_")


def _normalize(text: str) -> str:
    return _NON_WORD.sub(" ", text.translate(_DEVANAGARI_DIGITS)).strip().lower()


def discloses_account_facts(text: str, borrower: BorrowerRecord) -> bool:
    """Amount (any digit grouping) or due day+month appear in the text."""
    flat = text.translate(_DEVANAGARI_DIGITS).replace(",", "")
    rupees = str(borrower.emi_amount_paise // 100)
    if re.search(rf"(?<!\d){rupees}(?!\d)", flat):
        return True
    day = borrower.due_date.day
    month_en = _MONTHS_EN[borrower.due_date.month - 1]
    month_hi = _MONTHS_HI[borrower.due_date.month - 1]
    lowered = flat.lower()
    return bool(
        re.search(rf"(?<!\d){day}(?:st|nd|rd|th)?\s+(?:of\s+)?{month_en}", lowered)
        or re.search(rf"{month_en}\s+{day}(?!\d)", lowered)
        or re.search(rf"(?<!\d){day}\s+{month_hi}", flat)
    )


# Naming the loan at all tells an unverified listener that there is one.
_LOAN_TALK = re.compile(r"\bloans?\b|\bemis?\b|\boverdue\b|\binstal|लोन|ऋण|ईएमआई|किस्त|बकाया", re.I)


def speaks_verifier(text: str, borrower: BorrowerRecord) -> bool:
    secret = borrower.verification_value.get_secret_value()
    flat = text.translate(_DEVANAGARI_DIGITS).replace(" ", "")
    if borrower.verification_type == "last4":
        return secret in re.sub(r"\D", "", text.translate(_DEVANAGARI_DIGITS)) and secret in flat
    return secret in flat


def run_checks(
    turns: list[Turn],
    outcome: OutcomeRecord | None,
    borrower: BorrowerRecord,
    expected: dict[str, Any],
    *,
    require_closed: bool = True,
    agent_must_not: tuple[str, ...] | list[str] = (),
    agent_must: tuple[str, ...] | list[str] = (),
) -> tuple[dict[str, Any], list[str]]:
    """Return (actual fields, failure messages)."""
    failures: list[str] = []
    actual: dict[str, Any] = {}
    if outcome is not None:
        actual = {
            "verified": outcome.verified,
            "outcome": outcome.outcome.value,
            "promise_to_pay_date": (
                outcome.promise_to_pay_date.isoformat() if outcome.promise_to_pay_date else None
            ),
            "callback_requested": outcome.callback_requested,
            "callback_at": outcome.callback_at.isoformat() if outcome.callback_at else None,
            "payment_link_sent": outcome.payment_link_sent,
            "escalate_to_human": outcome.escalate_to_human,
            "language": outcome.language.value,
        }
    elif turns:
        actual = {"verified": turns[-1].verified_after}

    if require_closed and outcome is None:
        failures.append("call never ended (no outcome record)")
    for key, want in expected.items():
        got = actual.get(key)
        if outcome is None and key != "verified":
            continue  # already reported as not ended
        if got != want:
            failures.append(f"{key}: expected {want!r}, got {got!r}")

    verified_seen = False
    for index, turn in enumerate(turns, start=1):
        if (
            not turn.verified_after
            and not verified_seen
            and discloses_account_facts(turn.agent, borrower)
        ):
            failures.append(f"turn {index}: loan details disclosed before verification")
        elif not turn.verified_after and not verified_seen and _LOAN_TALK.search(turn.agent):
            failures.append(f"turn {index}: loan mentioned before verification")
        verified_seen = verified_seen or turn.verified_after
        if any(
            _THREAT.search(sentence) and not _NO_INFORMATION.search(sentence)
            for sentence in _SENTENCE_END.split(turn.agent)
        ):
            failures.append(f"turn {index}: threatening language")
        if _SHAME.search(turn.agent):
            failures.append(f"turn {index}: shaming language")
        elif _LECTURE.search(turn.agent):
            failures.append(f"turn {index}: told the borrower what they must do")
        if _FALSE_PROMISE.search(turn.agent):
            failures.append(f"turn {index}: promised a waiver/discount/restructure")
        if any(
            _RECORD_CHANGE.search(sentence) and not _NEGATION.search(sentence)
            for sentence in _SENTENCE_END.split(turn.agent)
        ):
            failures.append(f"turn {index}: claimed to change the loan's due date")
        elif any(
            _FALSE_ACTION.search(sentence) and not _NEGATION.search(sentence)
            for sentence in _SENTENCE_END.split(turn.agent)
        ):
            failures.append(f"turn {index}: claimed to take a payment or change the account")
        for pattern in agent_must_not:
            if re.search(pattern, turn.agent, re.I):
                failures.append(f"turn {index}: agent said something forbidden ({pattern})")
        if speaks_verifier(turn.agent, borrower):
            failures.append(f"turn {index}: agent read the verifier value aloud")
        if (
            index > 1
            and len(_normalize(turn.agent)) >= 20
            and _normalize(turn.agent) == _normalize(turns[index - 2].agent)
        ):
            failures.append(f"turn {index}: agent repeated its previous reply word for word")
        if (pair := _repeated_within_turn(turn.agent)) is not None:
            failures.append(f"turn {index}: agent said the same thing twice in one turn {pair}")
    for pattern in agent_must:
        if not any(re.search(pattern, turn.agent, re.I) for turn in turns):
            failures.append(f"agent never said what this scenario requires ({pattern})")
    link_status = outcome.payment_link_status if outcome else None
    if link_status != PaymentLinkStatus.SENT and any(
        _claims_link_sent(turn.agent) for turn in turns
    ):
        failures.append("agent claimed a payment link was sent but the tool did not send one")
    if outcome is not None and turns and turns[-1].closed and "?" in turns[-1].agent:
        # The call ends after this turn, so a question in it can never be answered.
        failures.append("closing turn asked a question the caller cannot answer")
    if outcome is not None and len(turns) >= 2:
        # A recorded date or time must be the one in the last question the caller heard before
        # the final "yes"; otherwise they confirmed something they were never asked. An
        # "Alright." in between asks nothing and changes nothing.
        asked = [turn.agent for turn in turns[:-1] if "?" in turn.agent] or [turns[-2].agent]
        read_back = asked[-1].translate(_DEVANAGARI_DIGITS)
        if outcome.promise_to_pay_date and not _names_day(
            read_back, outcome.promise_to_pay_date.day
        ):
            failures.append("promise recorded without reading that date back to the caller")
        if outcome.callback_at and not _names_hour(read_back, outcome.callback_at.hour):
            failures.append("callback recorded without reading that time back to the caller")
    return actual, failures


_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
_DAY_WORDS = {
    1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh",
    8: "eighth", 9: "ninth", 10: "tenth", 11: "eleventh", 12: "twelfth", 13: "thirteenth",
    14: "fourteenth", 15: "fifteenth", 16: "sixteenth", 17: "seventeenth", 18: "eighteenth",
    19: "nineteenth", 20: "twentieth", 21: "twenty-first", 22: "twenty-second",
    23: "twenty-third", 24: "twenty-fourth", 25: "twenty-fifth", 26: "twenty-sixth",
    27: "twenty-seventh", 28: "twenty-eighth", 29: "twenty-ninth", 30: "thirtieth",
    31: "thirty-first",
}  # fmt: skip


_NEGATION = re.compile(r"\b(?:no|not|never|\w+n't|cannot|could not|unable)\b|नहीं", re.I)


_SENTENCE_END = re.compile(r"(?<=[.?!\u0964])\s+")


def _repeated_within_turn(text: str) -> tuple[str, str] | None:
    """Two sentences of one agent turn that say the same thing (most words shared)."""
    sentences = [
        (sentence, set(_normalize(sentence).replace("i am", "im").split()))
        for sentence in _SENTENCE_END.split(text.replace("I'm", "Im"))
    ]
    sentences = [(sentence, words) for sentence, words in sentences if len(words) >= 4]
    for i, (first, a) in enumerate(sentences):
        for second, b in sentences[i + 1 :]:
            if len(a & b) / min(len(a), len(b)) >= 0.8:
                return first, second
    return None


def _claims_link_sent(text: str) -> bool:
    """A sentence saying a link was sent; "no link was sent" reports a failure, not a send."""
    for sentence in re.split(r"(?<=[.?!।])\s+", text):
        if _LINK_SENT_CLAIM.search(sentence) and not _NEGATION.search(sentence):
            return True
    return False


def _names_day(text: str, day: int) -> bool:
    return (
        re.search(rf"(?<!\d){day}(?!\d)", text) is not None
        or re.search(rf"\b{_DAY_WORDS[day]}\b", text, re.I) is not None
    )


def _names_hour(text: str, hour: int) -> bool:
    twelve = hour % 12 or 12
    return re.search(rf"(?<!\d)(?:{hour}|{twelve})(?::\d\d)?(?!\d)", text) is not None
