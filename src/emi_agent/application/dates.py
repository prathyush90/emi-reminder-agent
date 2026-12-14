"""Conservative deterministic date/time parsing for payment and callback turns."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from .spoken_numbers import hindi_number_words_to_digits

IST = ZoneInfo("Asia/Kolkata")

_MONTH_ALIASES = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
    "जनवरी": 1,
    "फरवरी": 2,
    "मार्च": 3,
    "अप्रैल": 4,
    "मई": 5,
    "जून": 6,
    "जुलाई": 7,
    "अगस्त": 8,
    "सितंबर": 9,
    "अक्टूबर": 10,
    "नवंबर": 11,
    "दिसंबर": 12,
    # Common alternative spellings in Hindi transcripts.
    "फ़रवरी": 2,
    "अप्रेल": 4,
    "अगस्त्": 8,
    "सितम्बर": 9,
    "अक्तूबर": 10,
    "नवम्बर": 11,
    "दिसम्बर": 12,
}
_MONTH_PATTERN = "|".join(
    re.escape(month) for month in sorted(_MONTH_ALIASES, key=len, reverse=True)
)
_ISO_DATE = re.compile(r"(?<!\d)(20\d{2})-(\d{1,2})-(\d{1,2})(?!\d)")
_NUMERIC_DATE = re.compile(r"(?<!\d)(\d{1,2})[./-](\d{1,2})[./-](20\d{2})(?!\d)")
_DAY_MONTH = re.compile(
    rf"(?<!\w)(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_PATTERN})(?:,?\s+(20\d{{2}}))?(?!\w)",
    re.IGNORECASE,
)
# "by the 20th", "on the 1st": a day of the month without a month name.
_BARE_DAY = re.compile(
    r"\b(?:the|on|by|before|till|until)\s+(\d{1,2})(?:st|nd|rd|th)\b(?!\s+(?:of\s+)?[a-z\u0900-\u097f])",
    re.I,
)
_ORDINAL_DAYS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9, "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13,
    "fourteenth": 14, "fifteenth": 15, "sixteenth": 16, "seventeenth": 17, "eighteenth": 18,
    "nineteenth": 19, "twentieth": 20, "thirtieth": 30,
}  # fmt: skip
_ORDINAL_WORD = re.compile(
    r"\b(?:(twenty|thirty)[\s-]+)?(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|"
    r"tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|eighteenth|"
    r"nineteenth|twentieth|thirtieth)\b",
    re.I,
)


# "December one", said for the first. "December two thousand" is a year.
_NUMBER_DAYS = dict(
    zip("one two three four five six seven eight nine ten".split(), range(1, 11), strict=True)
)
_MONTH_THEN_NUMBER = re.compile(
    rf"\b({_MONTH_PATTERN})\s+({'|'.join(_NUMBER_DAYS)})\b(?!\s+(?:thousand|hundred))", re.I
)


def _spelled_days_to_digits(text: str) -> str:
    """Rewrite spoken day ordinals ("twenty-first") as "21st" so the date patterns apply."""

    def replace(match: re.Match[str]) -> str:
        tens = {"twenty": 20, "thirty": 30}.get((match.group(1) or "").lower(), 0)
        unit = _ORDINAL_DAYS[match.group(2).lower()]
        if tens and unit >= 10:
            return match.group(0)  # "twenty tenth" is not a day
        day = tens + unit
        if not 1 <= day <= 31:
            return match.group(0)
        suffix = "th" if 10 <= day % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")
        return f"{day}{suffix}"

    text = _MONTH_THEN_NUMBER.sub(
        lambda m: f"{m.group(1)} {_NUMBER_DAYS[m.group(2).lower()]}", text
    )
    return _ORDINAL_WORD.sub(replace, text)


_MONTH_DAY = re.compile(
    # "December 20th", and the Hindi order "दिसंबर की 20 तारीख" / "December ki 20 tarikh".
    rf"(?<!\w)({_MONTH_PATTERN})\s+(?:(?:की|ki)\s+)?(\d{{1,2}})(?:st|nd|rd|th)?"
    rf"(?:,?\s+(20\d{{2}}))?(?!\w)",
    re.IGNORECASE,
)
_TIME_12H = re.compile(r"(?<!\d)(\d{1,2})(?::([0-5]\d))?\s*(a\.?m\.?|p\.?m\.?)(?!\w)", re.I)
_TIME_24H = re.compile(r"(?<!\d)([01]?\d|2[0-3]):([0-5]\d)(?!\d)")
_WEEKDAYS = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}


@dataclass(frozen=True)
class DateParseResult:
    status: str
    value: date | None = None
    reason: str | None = None
    # Every date the text named, when it named more than one.
    candidates: tuple[date, ...] = ()


@dataclass(frozen=True)
class CallbackParseResult:
    status: str
    value: datetime | None = None
    date_value: date | None = None
    reason: str | None = None


def parse_payment_date(text: str, *, today: date) -> DateParseResult:
    """Accept explicit Indian-style dates and clear relative dates; reject ambiguity."""
    text = _spelled_days_to_digits(hindi_number_words_to_digits(text))
    lowered = text.casefold()
    candidates: list[date] = []
    # कल and परसों mean both "yesterday"/"tomorrow" and "day before"/"day after". Promise and
    # callback dates are always ahead, so here they can only mean tomorrow / the day after.
    # (Python's Unicode word boundaries are unreliable around Devanagari, hence the lookarounds.)
    if re.search(r"(?<![\u0900-\u097F])परसों(?![\u0900-\u097F])", text) or re.search(
        r"\bpars[oa]n?\b", lowered
    ):
        candidates.append(today + timedelta(days=2))
    elif re.search(r"(?<![\u0900-\u097F])कल(?![\u0900-\u097F])", text) or re.search(
        r"\bkal\b", lowered
    ):
        candidates.append(today + timedelta(days=1))

    invalid = False
    missing_year = False
    recent_past: date | None = None

    for match in _ISO_DATE.finditer(text):
        try:
            candidates.append(date(int(match.group(1)), int(match.group(2)), int(match.group(3))))
        except ValueError:
            invalid = True

    for match in _NUMERIC_DATE.finditer(text):
        day, month, year = (int(part) for part in match.groups())
        if day <= 12 and month <= 12 and day != month:
            return DateParseResult("ambiguous", reason="numeric date order is unclear")
        try:
            candidates.append(date(year, month, day))
        except ValueError:
            invalid = True

    for match in _DAY_MONTH.finditer(text):
        day, month_name, year = match.groups()
        month = _MONTH_ALIASES[month_name.casefold()]
        parsed = _make_month_date(int(day), month, int(year) if year else None, today)
        if parsed is None:
            if year is None:
                missing_year = True
                recent_past = recent_past or _recent_past(int(day), month, today)
            else:
                invalid = True
        else:
            candidates.append(parsed)

    for match in _MONTH_DAY.finditer(text):
        month_name, day, year = match.groups()
        month = _MONTH_ALIASES[month_name.casefold()]
        parsed = _make_month_date(int(day), month, int(year) if year else None, today)
        if parsed is None:
            if year is None:
                missing_year = True
                recent_past = recent_past or _recent_past(int(day), month, today)
            else:
                invalid = True
        else:
            candidates.append(parsed)

    if not candidates:
        for match in _BARE_DAY.finditer(text):
            day = int(match.group(1))
            month, year = today.month, today.year
            if day < today.day:
                month, year = (1, year + 1) if month == 12 else (month + 1, year)
            try:
                candidates.append(date(year, month, day))
            except ValueError:
                invalid = True

    if re.search(r"\b(?:today|आज)\b", lowered):
        candidates.append(today)
    if re.search(r"\bday after tomorrow\b", lowered):
        candidates.append(today + timedelta(days=2))
    elif re.search(r"\btomorrow\b", lowered):
        candidates.append(today + timedelta(days=1))

    days_ahead = re.search(r"\bin\s+(\d{1,2})\s+days?\b", lowered)
    if days_ahead:
        offset = int(days_ahead.group(1))
        if offset > 30:
            return DateParseResult("ambiguous", reason="relative date is too far to infer safely")
        candidates.append(today + timedelta(days=offset))

    for weekday, weekday_index in _WEEKDAYS.items():
        if re.search(rf"\b(?:next\s+)?{weekday}\b", lowered):
            delta = (weekday_index - today.weekday()) % 7
            if delta == 0 or re.search(rf"\bnext\s+{weekday}\b", lowered):
                delta = delta or 7
            candidates.append(today + timedelta(days=delta))

    unique = set(candidates)
    if len(unique) > 1:
        return DateParseResult(
            "ambiguous",
            reason="utterance contains conflicting date candidates",
            candidates=tuple(sorted(unique)),
        )
    if not unique:
        if missing_year and recent_past is not None:
            # "the 1st of December" said on 12 December means a date that has passed.
            return DateParseResult("past", value=recent_past, reason="date is before the call date")
        if missing_year:
            return DateParseResult("ambiguous", reason="year omitted for a date earlier this year")
        if invalid:
            return DateParseResult("invalid", reason="date is not valid on the calendar")
        return DateParseResult("missing", reason="no supported date was recognized")
    value = next(iter(unique))
    if value < today:
        return DateParseResult("past", value=value, reason="date is before the call date")
    return DateParseResult("found", value=value)


# A clock hour with a part of the day: "6 in the evening", "evening at 6", "शाम 6 बजे".
_HOUR_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}  # fmt: skip
_MINUTE_WORDS = {"fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}
_DAYPART = (
    r"(?P<part>morning|afternoon|evening|night|tonight|subah|dopahar|shaam|sham|raat|"
    r"सुबह|दोपहर|शाम|रात)"
)
_CLOCK = r"(?P<hour>\d{1,2})(?:[:.](?P<minute>[0-5]\d))?(?:\s*(?:o'?\s?clock|baje|बजे))?"
# Hour first ("6 in the evening") or the part of day first ("evening at 6", "शाम 6 बजे").
_LINK_WORDS = r"(?:(?:in|of|the|at|this|tomorrow|today|ko|को|के|ke|around|about|by)\s+)"
_HOUR_THEN_PART = re.compile(rf"(?<![\d:]){_CLOCK}\s+{_LINK_WORDS}{{0,3}}{_DAYPART}", re.I)
_PART_THEN_HOUR = re.compile(rf"{_DAYPART}\s+{_LINK_WORDS}{{0,2}}{_CLOCK}(?![\d:])", re.I)
_PM_PARTS = {"afternoon", "evening", "night", "tonight", "dopahar", "shaam", "sham", "raat"}
_PM_PARTS |= {"दोपहर", "शाम", "रात"}
_NIGHT_PARTS = {"night", "tonight", "raat", "रात"}


def _hour_words_to_digits(text: str) -> str:
    pattern = r"\b(" + "|".join(_HOUR_WORDS) + r")\b"
    text = re.sub(pattern, lambda m: str(_HOUR_WORDS[m.group(1).lower()]), text, flags=re.I)
    # "two thirty pm", "five forty five pm"
    minutes = r"(?<![\d:])(\d{1,2})\s+(" + "|".join(_MINUTE_WORDS) + r")\b(?:\s+(5)\b)?"
    return re.sub(
        minutes,
        lambda m: f"{m.group(1)}:{_MINUTE_WORDS[m.group(2).lower()] + int(m.group(3) or 0)}",
        text,
        flags=re.I,
    )


def _daypart_time(text: str) -> time | None:
    match = _HOUR_THEN_PART.search(text) or _PART_THEN_HOUR.search(text)
    if not match:
        return None
    hour, minute = int(match.group("hour")), int(match.group("minute") or 0)
    part = match.group("part").casefold()
    if not 1 <= hour <= 12:
        return None
    if part in _NIGHT_PARTS and hour < 6:
        return None  # "2 at night" is unusual for a callback: ask instead of guessing
    pm = part in _PM_PARTS
    if pm and hour != 12:
        hour += 12
    if not pm and hour == 12:
        hour = 0
    return time(hour, minute)


def parse_time(text: str) -> time | None:
    text = _hour_words_to_digits(text)
    match = _TIME_12H.search(text)
    if match:
        hour, minute, marker = match.groups()
        hour = int(hour)
        minute = int(minute or 0)
        if not 1 <= hour <= 12:
            return None
        is_pm = marker.casefold().startswith("p")
        hour = (hour % 12) + (12 if is_pm else 0)
        return time(hour, minute)
    daypart = _daypart_time(text)
    if daypart is not None:
        return daypart
    match = _TIME_24H.search(text)
    if match:
        return time(int(match.group(1)), int(match.group(2)))
    return None


def parse_callback_datetime(text: str, *, today: date) -> CallbackParseResult:
    parsed_date = parse_payment_date(text, today=today)
    if parsed_date.status != "found" or parsed_date.value is None:
        return CallbackParseResult(
            parsed_date.status, date_value=parsed_date.value, reason=parsed_date.reason
        )
    parsed_time = parse_time(text)
    if parsed_time is None:
        return CallbackParseResult(
            "missing_time", date_value=parsed_date.value, reason="callback time was not explicit"
        )
    return CallbackParseResult(
        "found",
        value=datetime.combine(parsed_date.value, parsed_time, tzinfo=IST),
        date_value=parsed_date.value,
    )


def _recent_past(day: int, month: int, today: date) -> date | None:
    """A yearless date within the last 90 days, read as this year's (already passed) date."""
    try:
        value = date(today.year, month, day)
    except ValueError:
        return None
    return value if timedelta(0) < today - value <= timedelta(days=90) else None


def _make_month_date(day: int, month: int, year: int | None, today: date) -> date | None:
    chosen_year = year or today.year
    try:
        result = date(chosen_year, month, day)
    except ValueError:
        return None
    if year is None and result < today:
        # Do not silently roll the year forward; ask the caller to state it.
        return None
    return result


# ---- date of birth ---------------------------------------------------------------------------

_YEAR = r"(19\d{2}|20[0-2]\d)"
_DOB_DAY_MONTH_YEAR = re.compile(
    rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_PATTERN}),?\s+{_YEAR}(?!\d)", re.I
)
_DOB_MONTH_DAY_YEAR = re.compile(
    rf"(?<!\w)({_MONTH_PATTERN})\s+(?:(?:की|ki)\s+)?(\d{{1,2}})(?:st|nd|rd|th)?"
    rf"(?:\s+(?:तारीख|tarikh|taarikh))?,?\s+{_YEAR}(?!\d)",
    re.I,
)
_DOB_YEAR_MONTH_DAY = re.compile(
    rf"(?<!\d){_YEAR},?\s+({_MONTH_PATTERN})\s+(\d{{1,2}})(?:st|nd|rd|th)?(?!\d)", re.I
)
# Indian order with a numeric month: "12 4 1988", "12/04/1988", "12-4-1988".
_DOB_NUMERIC = re.compile(rf"(?<!\d)(\d{{1,2}})[\s/.-]+(\d{{1,2}})[\s/.-]+{_YEAR}(?!\d)")
_DOB_ISO = re.compile(rf"(?<!\d){_YEAR}-(\d{{1,2}})-(\d{{1,2}})(?!\d)")


def parse_spoken_dob(text: str) -> date | None:
    """A complete date of birth said in the caller's own words, or None.

    Only a full day, month and year counts; anything partial or conflicting returns None
    (the model's reading is used then). Hindi number words, in Devanagari or Roman letters,
    are read first, so "बारह अप्रैल उन्नीस सौ अठासी" is 12 April 1988.
    """
    text = _spelled_days_to_digits(hindi_number_words_to_digits(text))
    found: set[date] = set()
    for match in _DOB_DAY_MONTH_YEAR.finditer(text):
        found.add(_dob(match.group(3), _MONTH_ALIASES[match.group(2).casefold()], match.group(1)))
    for match in _DOB_MONTH_DAY_YEAR.finditer(text):
        found.add(_dob(match.group(3), _MONTH_ALIASES[match.group(1).casefold()], match.group(2)))
    for match in _DOB_YEAR_MONTH_DAY.finditer(text):
        found.add(_dob(match.group(1), _MONTH_ALIASES[match.group(2).casefold()], match.group(3)))
    for match in _DOB_ISO.finditer(text):
        found.add(_dob(match.group(1), match.group(2), match.group(3)))
    if not found:
        for match in _DOB_NUMERIC.finditer(text):
            found.add(_dob(match.group(3), match.group(2), match.group(1)))
    found.discard(None)  # type: ignore[arg-type]
    return next(iter(found)) if len(found) == 1 else None


def _dob(year: str | int, month: str | int, day: str | int) -> date | None:
    try:
        return date(int(year), int(month), int(day))
    except ValueError:
        return None
