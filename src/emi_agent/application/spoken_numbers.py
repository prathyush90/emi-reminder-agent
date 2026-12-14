"""Hindi number words to digits, as a reading aid for the model.

Hindi has a distinct word for every number from 0 to 99, and the 8B model converts the
larger ones unreliably ("उन्नीस सौ बानवे" came back as 1999 instead of 1992). Speech
recognition offers the same normalisation as a "numerals" option. The model still receives
the caller's own words and decides what they mean; this only adds a digit rendering of them.

Composition follows how dates and years are spoken: "<n> सौ <m>" is n*100+m (so "उन्नीस सौ
बानवे" is 1992), "<n> हज़ार <m>" is n*1000+m ("दो हज़ार छब्बीस" is 2026). Number words that
are not joined by सौ/हज़ार stay separate, so digit-by-digit answers ("एक नौ पाँच चार") become
"1 9 5 4".
"""

from __future__ import annotations

import re

_HINDI_0_99 = (
    "शून्य एक दो तीन चार पांच छह सात आठ नौ "
    "दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस "
    "बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस "
    "तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस "
    "चालीस इकतालीस बयालीस तैंतालीस चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास "
    "पचास इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ "
    "साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर "
    "सत्तर इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उन्यासी "
    "अस्सी इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी "
    "नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे"
).split()
# Spelling variants that the loose key below does not already cover.
_VARIANTS = {
    "छः": 6, "छे": 6, "छै": 6, "छेह": 6, "नो": 9, "चौवालीस": 44, "इक्कावन": 51, "उनासी": 79,
    "उन्नासी": 79, "उनयासी": 79, "नवे": 90, "शुन्य": 0, "जीरो": 0, "ज़ीरो": 0, "अरसठ": 68,
    "सरसठ": 67, "तिरेसठ": 63, "चौसठ": 64, "इकत्तर": 71, "बहात्तर": 72, "अठत्तर": 78,
    "बहतर": 72, "सतासी": 87,
}  # fmt: skip

# Hindi number words in Roman script (Hinglish transcripts). Several are also English words
# ("do", "teen", "char", "das", "saat"), so Roman words are read as numbers only next to a
# month name, सौ/हज़ार (sau/hazaar), or another number word.
_ROMAN = {
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5, "chhe": 6,
    "chhah": 6, "chah": 6, "saat": 7, "aath": 8, "nau": 9, "das": 10, "dus": 10, "gyarah": 11,
    "gyara": 11, "barah": 12, "bara": 12, "baarah": 12, "terah": 13, "tera": 13, "chaudah": 14,
    "chauda": 14, "pandrah": 15, "pandra": 15, "solah": 16, "sola": 16, "satrah": 17,
    "satra": 17, "atharah": 18, "athara": 18, "unnis": 19, "unnees": 19, "unis": 19,
    "bees": 20, "ikkees": 21, "ikkis": 21, "baees": 22, "bais": 22, "baais": 22, "teis": 23,
    "tees": 30, "chaubees": 24, "chaubis": 24, "pachchees": 25, "pachees": 25, "pachis": 25,
    "chhabbees": 26, "chhabbis": 26, "chabbis": 26, "sattaees": 27, "sattais": 27,
    "atthaees": 28, "atthais": 28, "athais": 28, "untees": 29, "untis": 29, "ikattees": 31,
    "ikattis": 31, "iktees": 31, "iktis": 31, "pachaas": 50, "pachas": 50, "chalees": 40,
    "chalis": 40, "sattar": 70, "assi": 80, "athasi": 88, "atthasi": 88, "nabbe": 90,
    "baanve": 92, "baanbe": 92,
}  # fmt: skip
# Read as a number next to a month name only when it is not also a common English word.
_ROMAN_AMBIGUOUS = {"do", "teen", "char", "das", "bara", "tera", "sola"}
_ROMAN_HUNDRED = {"sau", "so"}
_ROMAN_THOUSAND = {"hazaar", "hazar", "hajar", "hajaar"}
_ROMAN_ANCHORS = {
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep",
    "sept", "oct", "nov", "dec", "tarikh", "taarikh", "tareekh",
}  # fmt: skip


def _key(word: str) -> str:
    """A loose spelling key: transcripts vary in nasal marks, nukta, vowel length,
    doubled consonants and the -बे/-वे ending, so all of those are folded together."""
    word = word.replace("ँ", "ं").replace("़", "")
    word = word.replace("ी", "ि").replace("ू", "ु")
    word = re.sub(r"(.)्\1", r"\1", word)  # सत्तर -> सतर, पच्चीस -> पचिस
    word = word.replace("ट्ठ", "ठ").replace("ड्ड", "ड").replace("्", "")
    if word.endswith("बे"):
        word = word[:-2] + "वे"
    return word


_VALUES: dict[str, int] = {}
for _value, _word in enumerate(_HINDI_0_99):
    _VALUES.setdefault(_key(_word), _value)
_VALUES.update({_key(word): value for word, value in _VARIANTS.items()})
_HUNDRED = {_key("सौ")}
_THOUSAND = {_key("हज़ार"), _key("हजार")}
_WORD = re.compile(r"[\u0900-\u0963\u0966-\u097F]+")  # Devanagari letters, not । or ॥


def hindi_number_words_to_digits(text: str) -> str:
    """Rewrite Hindi number words (Devanagari or Roman) as digits, and runs of English digit
    words ("seven three zero six"); everything else is left untouched."""
    return _english_digit_runs(_devanagari_to_digits(_roman_to_digits(text)))


_ENGLISH_DIGITS = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9,
}  # fmt: skip
# Three or more digit words in a row, separated only by spaces, commas or hyphens: a digit-by-
# digit answer (the 8B model read "fine seven three zero six" as 5370). Shorter runs ("one or
# two", "two three days") stay words.
_ENGLISH_RUN = re.compile(
    rf"\b(?:{'|'.join(_ENGLISH_DIGITS)})(?:[\s,-]+(?:{'|'.join(_ENGLISH_DIGITS)})){{2,}}\b",
    re.I,
)


def _english_digit_runs(text: str) -> str:
    def digits(match: re.Match[str]) -> str:
        words = re.findall(r"[a-z]+", match.group(0).casefold())
        return " ".join(str(_ENGLISH_DIGITS[word]) for word in words)

    return _ENGLISH_RUN.sub(digits, text)


_DIGIT_RUN = re.compile(r"(?<!\d)\d+(?:[\s,-]+\d+)*(?!\d)")


def spoken_four_digit_groups(text: str) -> list[str]:
    """Every four-digit group in the caller's words, in order: "four eight two one" or
    "48 21" is "4821". Longer and shorter runs are left out, not guessed at."""

    def groups(words: str) -> list[str]:
        runs = (
            re.sub(r"\D", "", run.group(0))
            for run in _DIGIT_RUN.finditer(hindi_number_words_to_digits(words))
        )
        return [run for run in runs if len(run) == 4]

    # A caller who pauses between digits is transcribed with full stops: "Four. Eight. Two. One."
    return groups(text) or groups(re.sub(r"[.…।]+", " ", text))


_ONE_DIGIT = re.compile(rf"\d|\b(?:{'|'.join(_ENGLISH_DIGITS)})\b", re.I)
_OTHER_NUMBER_WORDS = re.compile(r"\b(?:double|triple|hundred|thousand)\b|डबल|ट्रिपल", re.I)
# "eighty one" is two digits, like "eighteen" and "ten".
_TWO_DIGITS = re.compile(
    r"\b(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
    r"(?:[\s-]+(?:one|two|three|four|five|six|seven|eight|nine)\b)?|"
    r"ten|eleven|twelve|\w+teen)\b",
    re.I,
)


def says_fewer_than_four_digits(text: str) -> bool:
    """One to three digits in all: "four eight two", "four eighty one". "Double two" and the like
    are left to the model."""
    if _OTHER_NUMBER_WORDS.search(text):
        return False
    text = _TWO_DIGITS.sub(" 00 ", hindi_number_words_to_digits(text))
    return 1 <= len(_ONE_DIGIT.findall(text)) <= 3


_ROMAN_WORD = re.compile(r"[A-Za-z]+")


def _roman_to_digits(text: str) -> str:
    tokens = list(_ROMAN_WORD.finditer(text))
    words = [token.group(0).casefold() for token in tokens]
    out: list[str] = []
    cursor = 0
    index = 0
    while index < len(tokens):
        value, consumed, composed = _read_roman(words, index)
        if consumed and not composed:
            before = words[index - 1] if index else ""
            after = words[index + consumed] if index + consumed < len(words) else ""
            beside_month = before in _ROMAN_ANCHORS or after in _ROMAN_ANCHORS
            if not beside_month or words[index] in _ROMAN_AMBIGUOUS:
                consumed = 0
        if consumed == 0:
            index += 1
            continue
        out.append(text[cursor : tokens[index].start()])
        out.append(str(value))
        cursor = tokens[index + consumed - 1].end()
        index += consumed
    out.append(text[cursor:])
    return "".join(out)


def _read_roman(words: list[str], index: int) -> tuple[int, int, bool]:
    """Parse "[n hazaar] [n sau] [n]" in Roman script: (value, words used, used a multiplier)."""
    total = 0
    pending: int | None = None
    composed = False
    position = index
    while position < len(words):
        word = words[position]
        if word in _ROMAN:
            if pending is not None:
                break
            pending = _ROMAN[word]
        elif word in _ROMAN_THOUSAND and pending is not None:
            total += pending * 1000
            pending = None
            composed = True
        elif word in _ROMAN_HUNDRED and pending is not None:
            total += pending * 100
            pending = None
            composed = True
        else:
            break
        position += 1
    used = position - index
    if used == 0:
        return 0, 0, False
    if pending is not None:
        total += pending
    return total, used, composed


def _devanagari_to_digits(text: str) -> str:
    tokens = list(_WORD.finditer(text))
    if not tokens:
        return text
    out: list[str] = []
    cursor = 0
    index = 0
    while index < len(tokens):
        value, consumed = _read_number(tokens, index, text)
        if consumed == 0:
            index += 1
            continue
        start = tokens[index].start()
        end = tokens[index + consumed - 1].end()
        out.append(text[cursor:start])
        out.append(str(value))
        cursor = end
        index += consumed
    out.append(text[cursor:])
    return "".join(out)


def _read_number(tokens: list[re.Match[str]], index: int, text: str) -> tuple[int, int]:
    """Parse "[n हज़ार] [n सौ] [n]" starting at tokens[index]; return (value, tokens used)."""
    total = 0
    used = 0
    pending: int | None = None
    position = index
    while position < len(tokens):
        if position > index and text[tokens[position - 1].end() : tokens[position].start()].strip(
            " ,"
        ):
            break  # punctuation or other text between words ends the number
        word = _key(tokens[position].group(0))
        if word in _VALUES:
            if pending is not None:
                break  # two plain numbers in a row are separate numbers ("एक नौ")
            pending = _VALUES[word]
        elif word in _THOUSAND and pending is not None:
            total += pending * 1000
            pending = None
        elif word in _HUNDRED and pending is not None:
            total += pending * 100
            pending = None
        else:
            break
        position += 1
        used = position - index
    if used == 0:
        return 0, 0
    # A trailing multiplier word without a number before it is not part of the number.
    if pending is not None:
        total += pending
    return total, used
