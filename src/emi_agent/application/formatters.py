"""Indian rupee and date presentation for concise English/Hindi call text."""

from __future__ import annotations

import re
from datetime import date, datetime

from ..domain import Language

_MONTH_EN = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)
_MONTH_HI = (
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


def format_inr_amount(amount_paise: int) -> str:
    if amount_paise < 0:
        raise ValueError("EMI amount cannot be negative")
    rupees, paise = divmod(amount_paise, 100)
    formatted = _format_indian_grouping(rupees)
    if paise:
        return f"₹{formatted}.{paise:02d}"
    return f"₹{formatted}"


def format_spoken_date(value: date, language: Language) -> str:
    month = _MONTH_HI[value.month - 1] if language == Language.HI_IN else _MONTH_EN[value.month - 1]
    return f"{value.day} {month} {value.year}"


def format_spoken_datetime(value: datetime, language: Language) -> str:
    local = value
    if value.tzinfo is not None:
        from .dates import IST

        local = value.astimezone(IST)
    date_text = format_spoken_date(local.date(), language)
    hour = local.hour % 12 or 12
    if language == Language.HI_IN:
        marker = "सुबह" if local.hour < 12 else "शाम"
        return f"{date_text}, {marker} {hour}:{local.minute:02d}"
    marker = "AM" if local.hour < 12 else "PM"
    return f"{date_text} at {hour}:{local.minute:02d} {marker}"


def _format_indian_grouping(value: int) -> str:
    digits = str(value)
    if len(digits) <= 3:
        return digits
    last_three = digits[-3:]
    remaining = digits[:-3]
    groups: list[str] = []
    while remaining:
        groups.insert(0, remaining[-2:])
        remaining = remaining[:-2]
    return ",".join([*groups, last_three])


# --- Speech text for the TTS voice -------------------------------------------------------
# The configured Flux voice (flux-shreya-hi) reads every digit in Hindi, even inside an
# English sentence ("₹4,250" -> "चार हज़ार दो सौ पचास", "2026" -> "दो हज़ार छब्बीस").
# English sentences therefore get their numbers spelled out in Indian English words before
# synthesis. Captions keep the original text; Devanagari sentences are left unchanged.

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORDINAL_IRREGULAR = {
    "one": "first",
    "two": "second",
    "three": "third",
    "five": "fifth",
    "eight": "eighth",
    "nine": "ninth",
    "twelve": "twelfth",
}
_MONTHS_RE = "|".join((*_MONTH_EN, *(m[:3] for m in _MONTH_EN), "Sept"))
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_AMOUNT = re.compile(
    r"(?:₹|\bRs\.?|\bINR)\s?(\d[\d,]*)(?:\.(\d{1,2}))?(?:\s?(?:rupees|rs)\b)?", re.I
)
_AMOUNT_SUFFIX = re.compile(r"\b(\d[\d,]*)(?:\.(\d{1,2}))?\s?(rupees|rupee|rs)\b", re.I)
_DAY_MONTH = re.compile(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+({_MONTHS_RE})\b", re.I)
_MONTH_DAY = re.compile(rf"\b({_MONTHS_RE})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", re.I)
_TIME = re.compile(r"\b(\d{1,2}):(\d{2})\b")
_ORDINAL = re.compile(r"\b(\d+)(?:st|nd|rd|th)\b", re.I)
_YEAR = re.compile(r"\b(19\d{2}|20\d{2})\b")
_NUMBER = re.compile(r"\b\d[\d,]*\b")


def _below_thousand(n: int) -> str:
    words: list[str] = []
    if n >= 100:
        words += [_ONES[n // 100], "hundred"]
        n %= 100
        if n:
            words.append("and")
    if n >= 20:
        words.append(_TENS[n // 10] + (f"-{_ONES[n % 10]}" if n % 10 else ""))
    elif n or not words:
        words.append(_ONES[n])
    return " ".join(words)


def number_to_indian_english(n: int) -> str:
    """Cardinal words, Indian grouping: 125000 -> one lakh twenty-five thousand."""
    if n == 0:
        return "zero"
    parts: list[str] = []
    for value, name in ((10_000_000, "crore"), (100_000, "lakh"), (1_000, "thousand")):
        if n >= value:
            parts.append(f"{number_to_indian_english(n // value)} {name}")
            n %= value
    if n:
        parts.append(_below_thousand(n))
    return " ".join(parts)


def _ordinal(n: int) -> str:
    words = number_to_indian_english(n)
    head, _, last = words.rpartition(" ")
    hyphen_head, dash, last_part = last.rpartition("-")
    if dash:
        head, last = (f"{head} {hyphen_head}".strip(), last_part)
        joiner = "-"
    else:
        joiner = " "
    if last in _ORDINAL_IRREGULAR:
        last = _ORDINAL_IRREGULAR[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last += "th"
    return f"{head}{joiner}{last}".strip() if head else last


def _year(n: int) -> str:
    if 2000 <= n < 2010:
        return number_to_indian_english(n)
    high, low = divmod(n, 100)
    return f"{number_to_indian_english(high)} " + (
        "hundred"
        if low == 0
        else (f"oh {_ONES[low]}" if low < 10 else number_to_indian_english(low))
    )


def _rupees(whole: str, paise: str | None) -> str:
    spoken = f"{number_to_indian_english(int(whole.replace(',', '')))} rupees"
    if paise and int(paise):
        spoken += f" and {number_to_indian_english(int(paise.ljust(2, '0')))} paise"
    return spoken


# The flux-shreya-hi voice spells out "T-H-A-N-K" in exactly this phrase (reproduced every
# time in a TTS -> STT round trip); "Thanks for your time" is read normally.
_SPELLED_PHRASE = re.compile(r"\bthank you for your time\b", re.I)


def speech_text(text: str) -> str:
    """Return text for the TTS voice: English sentences get numbers spelled in English."""
    if text and not _DEVANAGARI.search(text):
        text = _SPELLED_PHRASE.sub(
            lambda m: ("T" if m.group(0)[0] == "T" else "t") + "hanks for your time", text
        )
    if not text or _DEVANAGARI.search(text) or not re.search(r"\d", text):
        return text
    text = _AMOUNT.sub(lambda m: _rupees(m.group(1), m.group(2)), text)
    text = _AMOUNT_SUFFIX.sub(lambda m: _rupees(m.group(1), m.group(2)), text)
    text = _DAY_MONTH.sub(lambda m: f"{_ordinal(int(m.group(1)))} {m.group(2)}", text)
    text = _MONTH_DAY.sub(lambda m: f"{m.group(1)} {_ordinal(int(m.group(2)))}", text)
    text = _TIME.sub(
        lambda m: (
            number_to_indian_english(int(m.group(1)))
            + ("" if m.group(2) == "00" else f" {_minutes(int(m.group(2)))}")
        ),
        text,
    )
    text = _ORDINAL.sub(lambda m: _ordinal(int(m.group(1))), text)
    text = _YEAR.sub(lambda m: _year(int(m.group(1))), text)
    return _NUMBER.sub(lambda m: _plain_number(m.group(0)), text)


def _minutes(minutes: int) -> str:
    return f"oh {_ONES[minutes]}" if minutes < 10 else number_to_indian_english(minutes)


def _plain_number(raw: str) -> str:
    digits = raw.replace(",", "")
    if "," not in raw and (len(digits) >= 5 or (len(digits) > 1 and digits.startswith("0"))):
        return " ".join(_ONES[int(d)] for d in digits)  # IDs and phone-like strings
    return number_to_indian_english(int(digits))
