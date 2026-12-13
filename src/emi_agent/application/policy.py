"""Deterministic guardrails around the model-proposed intent and wording."""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal

_YES = (
    re.compile(r"\b(?:yes|yeah|yep|correct|that's right|that is right|i agree)\b", re.I),
    re.compile(r"(?:हाँ|हां|जी|बिल्कुल|ठीक है|सही है)"),
)
_NO = (
    re.compile(r"\b(?:no|nope|not now|don't|do not|i disagree)\b", re.I),
    re.compile(r"(?:नहीं|नही|मत भेजें|मत भेजिए|नहीं चाहिए)"),
)
_STOP = (
    re.compile(r"\b(?:stop|do not call|don't call|no more calls|remove me|end the call)\b", re.I),
    re.compile(r"(?:फोन बंद|कॉल बंद|फोन मत|कॉल मत|मुझे कॉल न करें)"),
)
_WRONG_NUMBER = re.compile(
    r"\b(?:wrong number|you have the wrong|not the right person|doesn't live here|"
    r"does not live here|not this person)\b",
    re.I,
)
_THIRD_PARTY = re.compile(
    r"\b(?:i am|i'm|this is)\s+(?:his|her|their)\s+"
    r"(?:wife|husband|daughter|son|mother|father|brother|sister|friend)\b",
    re.I,
)
# Model-written sentences that must never reach the caller: a threat or consequence, shaming,
# pressure to pay right now, or a promise only a person can make. Checked on the model's own
# words, sentence by sentence, before they are spoken (never on what the caller said).
_CONSEQUENCE = re.compile(
    r"\b(?:legal (?:action|notice|steps|proceedings|department|team)|lawyers?|lawsuit|police|"
    r"court|arrest\w*|jail|prison|criminal|blacklist\w*|defaulter|repossess\w*|seiz\w+|confiscat\w*|"
    r"recovery agents?|"
    r"credit (?:score|record|history|rating)|cibil|consequences|regret|"
    r"(?:come|visit|send \w+) to your (?:home|house|office|workplace)|"
    r"(?:tell|inform|call|contact) your (?:family|employer|boss|neighbou?rs|relatives|office))\b|"
    r"कानूनी|पुलिस|अदालत|कोर्ट|जेल|गिरफ्तार|जब्त|वसूली एजेंट|सिबिल|क्रेडिट स्कोर|"
    r"अंजाम|पछता|बदनाम|(?:घर|ऑफिस|दफ्तर) (?:पर )?(?:आएँगे|आएंगे|भेजेंगे)",
    re.I,
)
_SHAMING = re.compile(
    r"\b(?:irresponsible|ashamed|shame|shameful|shameless|careless|lazy|disgrace\w*|dishonest|"
    r"liar|people like you|"
    r"your (?:\w+ )?(?:responsibilit(?:y|ies)|obligations?|duty))\b|"
    r"(?:आपक\w*|अपन\w*)[^।?!]*जिम्मेदारि?[ीय]|शर्म|लापरवाह|गैर[- ]?जिम्मेदार|कामचोर|बेईमान|झूठे",
    re.I,
)
_PRESSURE = re.compile(
    r"\b(?:last|final) (?:chance|warning|reminder)\b|"
    r"\b(?:must|have to|need to|better)\s+pay\b[^.?!]*\b(?:now|immediately|today|at once)\b|"
    r"\bpay\w*\b[^.?!]*\b(?:or else|right this \w+|this instant)\b|"
    r"\b(?:have|got) no choice\b|\b(?:don't|do not) have a choice\b|आखिरी (?:मौका|चेतावनी)|"
    r"(?:तुरंत|अभी के अभी|आज ही)[^।?!]*(?:भुगतान|पैसे|पेमेंट)[^।?!]*(?:करना होगा|करना पड़ेगा|देने होंगे)",
    re.I,
)
_PROMISE = re.compile(
    r"\b(?:i|we)(?:'ll| will| can| could| have|'ve)\s+(?:\w+\s+)?(?:waive\w*|reverse\w*|reduce\w*|"
    r"restructure\w*|extend\w*|cancel\w*|remove\w*|lower\w*|"
    r"(?:give|offer|get)\w*\s+(?:you\s+)?(?:a |an |some )?(?:\w+ )?"
    r"(?:discount|waiver|extension))\b|"
    r"\b(?:update|chang|mov|push|extend)\w* (?:back )?(?:the |your )?(?:\w+ )?due date\b|"
    r"\b(?:will be|has been|have been|is|are) (?:waived|reversed|written off|forgiven)\b|"
    r"माफ कर (?:दूँ|दूं|दे|दि|सक)|(?:छूट|डिस्काउंट|मोहलत) (?:दे|दूँ|दूं|मिल)|किस्त कम कर",
    re.I,
)
_NEGATED = re.compile(
    r"\b(?:no|not|never|nothing|without|unable|\w+n't|\w+n’t|cannot)\b|नहीं|(?<!\S)मत(?!\S)|बिना",
    re.I,
)
_CONDITION = re.compile(
    r"\b(?:if|unless|until|otherwise|or else)\b|अगर|यदि|वरना|(?<!\S)तो(?!\S)", re.I
)

_NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
    "first": "1",
    "second": "2",
    "third": "3",
    "fourth": "4",
    "fifth": "5",
    "sixth": "6",
    "seventh": "7",
    "eighth": "8",
    "ninth": "9",
    "tenth": "10",
    "eleventh": "11",
    "twelfth": "12",
    "thirteenth": "13",
    "fourteenth": "14",
    "fifteenth": "15",
    "sixteenth": "16",
    "seventeenth": "17",
    "eighteenth": "18",
    "nineteenth": "19",
    "twentieth": "20",
    "hundred": "100",
    "thousand": "1000",
    "lakh": "100000",
    "lakhs": "100000",
    "lac": "100000",
    "lacs": "100000",
    "million": "1000000",
    "crore": "10000000",
    "crores": "10000000",
    "billion": "1000000000",
    "pandrah": "15",
    "pachaas": "50",
    "pachas": "50",
    "sau": "100",
    "hazar": "1000",
    "hazaar": "1000",
    "एक": "1",
    "दो": "2",
    "तीन": "3",
    "चार": "4",
    "पांच": "5",
    "पाँच": "5",
    "छह": "6",
    "सात": "7",
    "आठ": "8",
    "नौ": "9",
    "दस": "10",
    "ग्यारह": "11",
    "बारह": "12",
    "तेरह": "13",
    "चौदह": "14",
    "पंद्रह": "15",
    "पन्द्रह": "15",
    "सोलह": "16",
    "सत्रह": "17",
    "अठारह": "18",
    "उन्नीस": "19",
    "बीस": "20",
    "पच्चीस": "25",
    "तीस": "30",
    "चालीस": "40",
    "पचास": "50",
    "साठ": "60",
    "सत्तर": "70",
    "अस्सी": "80",
    "नब्बे": "90",
    "सौ": "100",
    "हजार": "1000",
    "हज़ार": "1000",
    "लाख": "100000",
    "करोड़": "10000000",
}
_NUMBER_TOKEN = re.compile(
    r"(?<!\w)[0-9०-९][0-9०-९,]*(?:\.[0-9०-९]+)?(?!\w)|"
    + r"(?<!\w)(?:"
    + "|".join(sorted(map(re.escape, _NUMBER_WORDS), key=len, reverse=True))
    + r")(?!\w)",
    re.I,
)
_NUMBER_GROUP_GAP = re.compile(r"[\s-]*(?:and[\s-]*)?", re.I)
_NUMBER_SCALES = {
    "hundred": 100,
    "सौ": 100,
    "sau": 100,
    "thousand": 1000,
    "हजार": 1000,
    "हज़ार": 1000,
    "hazar": 1000,
    "hazaar": 1000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "लाख": 100_000,
    "million": 1_000_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
    "करोड़": 10_000_000,
    "billion": 1_000_000_000,
}
_DIGIT_TRANSLATION = str.maketrans("०१२३४५६७८९", "0123456789")


def classify_yes_no(text: str) -> bool | None:
    """Return True/False only for a clear answer; mixed or unclear speech returns None."""
    has_yes = any(pattern.search(text) for pattern in _YES)
    has_no = any(pattern.search(text) for pattern in _NO)
    if has_yes == has_no:
        return None
    return has_yes


def is_stop_request(text: str) -> bool:
    return any(pattern.search(text) for pattern in _STOP)


def is_wrong_number(text: str) -> bool:
    return bool(_WRONG_NUMBER.search(text))


def is_third_party(text: str) -> bool:
    return bool(_THIRD_PARTY.search(text))


def is_unsafe_model_text(sentence: str) -> bool:
    """True when a model-written sentence threatens, shames, presses or promises relief.

    "There's no legal action here" and "I can't waive that" are fine; a negation excuses a
    sentence unless it sits in a condition ("if you do not pay, we will call the police").
    """
    # One spelling for letters with and without the Hindi nukta dot (क़/क, ज़/ज).
    sentence = unicodedata.normalize("NFD", sentence).replace("\u093c", "")
    excused = _NEGATED.search(sentence) is not None and _CONDITION.search(sentence) is None
    if _PRESSURE.search(sentence):
        return True
    return not excused and any(
        pattern.search(sentence) for pattern in (_CONSEQUENCE, _SHAMING, _PROMISE)
    )


def is_hindi_text(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097f]", text))


def extract_numeric_mentions(text: str) -> tuple[str, ...]:
    """Normalize spoken English/Hindi cardinals and digit groups for conflict checks."""
    return tuple(_parse_number_group(tokens) for _, _, tokens in _number_groups(text))


def normalize_spoken_numbers(text: str) -> str:
    """Replace recognized number phrases with canonical digits, preserving other words."""
    groups = _number_groups(text)
    if not groups:
        return text
    parts: list[str] = []
    cursor = 0
    for start, end, tokens in groups:
        parts.extend((text[cursor:start], _parse_number_group(tokens)))
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def _number_groups(text: str) -> list[tuple[int, int, list[str]]]:
    matches = list(_NUMBER_TOKEN.finditer(text))
    if not matches:
        return []
    groups: list[tuple[int, int, list[str]]] = []
    start = matches[0].start()
    end = matches[0].end()
    tokens = [matches[0].group(0)]
    for match in matches[1:]:
        if _NUMBER_GROUP_GAP.fullmatch(text[end : match.start()]):
            tokens.append(match.group(0))
            end = match.end()
        else:
            groups.append((start, end, tokens))
            start, end, tokens = match.start(), match.end(), [match.group(0)]
    groups.append((start, end, tokens))
    return groups


def _parse_number_group(tokens: list[str]) -> str:
    total = Decimal(0)
    current = Decimal(0)
    for original in tokens:
        token = original.casefold().translate(_DIGIT_TRANSLATION).replace(",", "")
        if token in _NUMBER_SCALES:
            scale = _NUMBER_SCALES[token]
            value = current or Decimal(1)
            if scale == 100:
                current = value * scale
            else:
                total += value * scale
                current = Decimal(0)
            continue
        mapped = _NUMBER_WORDS.get(original.casefold())
        value = Decimal(mapped) if mapped is not None else Decimal(token)
        current += value
    value = total + current
    if value == value.to_integral_value():
        return str(int(value))
    return format(value.normalize(), "f")


# Barge-in classification. Fillers and acknowledgements are ordinary caller turns, except
# while agent audio is playing: then they are backchannel ("mm", "yeah", "हाँ जी") and must
# neither cut off the agent nor start a new turn. "no", "stop" and real words still do.
_BACKCHANNEL_TOKENS = frozenset(
    {
        # English fillers and acknowledgements
        "uh",
        "uhh",
        "um",
        "umm",
        "er",
        "erm",
        "ah",
        "eh",
        "hm",
        "hmm",
        "hmmm",
        "mm",
        "mmm",
        "mhm",
        "uh-huh",
        "mm-hmm",
        "yes",
        "yeah",
        "ya",
        "yep",
        "yup",
        "ok",
        "okay",
        "k",
        "right",
        "alright",
        "sure",
        "fine",
        "got",
        "it",
        "i",
        "see",
        # Hindi fillers and acknowledgements
        "हाँ",
        "हां",
        "हा",
        "जी",
        "हम्म",
        "हम",
        "अच्छा",
        "ठीक",
        "है",
        "ओके",
        "अं",
    }
)
_TOKEN_SPLIT = re.compile(r"[\s.,!?।…\"]+")


def is_backchannel(text: str) -> bool:
    """True for filler/acknowledgement-only speech such as "yeah okay" or "हाँ जी"."""
    tokens = [token for token in _TOKEN_SPLIT.split(text.strip().lower()) if token]
    return bool(tokens) and all(token in _BACKCHANNEL_TOKENS for token in tokens)


def is_barge_in_speech(text: str) -> bool:
    """True when speech heard over agent playback should interrupt it."""
    if is_backchannel(text):
        return False
    return sum(char.isalnum() for char in text) >= 2
