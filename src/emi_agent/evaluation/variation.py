"""Surface variation for the simulated borrower.

A scenario fixes what the borrower *means* (promise 20 December, refuse, dispute...). This
module changes how it is *said* on every run, so the agent is tested on many wordings rather
than one memorised script: synonym pools for generic replies, filler words, transcript-style
lowercase without punctuation, different date wordings and digits spoken as words or numerals.
Meaning is never changed: dates, digits and intent survive every rewrite.

Every run gets its own seeded generator, so a failing run can be replayed exactly.
"""

from __future__ import annotations

import random
import re

_DEVANAGARI = re.compile(r"[ऀ-ॿ]")

# Generic lines the borrower uses at fixed stages, and interchangeable ways to say them.
_POOLS: dict[str, tuple[str, ...]] = {
    "Yes, that's right.": (
        "Yes, that's right.",
        "Yes, correct.",
        "Yep, that's it.",
        "That's correct.",
        "Right, yes.",
        "Yes yes, correct.",
    ),
    "Yes.": ("Yes.", "Yeah.", "Yes, go ahead.", "Haan, yes."),
    "Yes, please send it.": (
        "Yes, please send it.",
        "Yes, send it.",
        "Sure, go ahead and send it.",
        "Okay, send the link.",
        "Yes please.",
    ),
    "Okay, thank you. Bye.": (
        "Okay, thank you. Bye.",
        "Alright, thanks. Bye.",
        "Okay bye.",
        "Thanks, that's all.",
        "Fine, bye.",
    ),
    "हाँ।": ("हाँ।", "जी हाँ।", "हाँ, सही है।", "हाँ जी, ठीक है।", "बिल्कुल।", "हां।"),
    "हाँ जी।": ("हाँ जी।", "जी हाँ।", "हाँ, सही है।", "हां जी।"),
    "हाँ, सही है।": ("हाँ, सही है।", "जी, बिल्कुल सही।", "हां, ठीक है।", "हाँ जी, यही तारीख।"),
    "हाँ जी, ठीक है।": ("हाँ जी, ठीक है।", "हां, ठीक है।", "जी हाँ, सही है।"),
    "Haan ji.": ("Haan ji.", "Ji haan.", "Haan.", "Haan bilkul."),
    "Haan, sahi hai.": (
        "Haan, sahi hai.",
        "Haan ji, sahi hai.",
        "Bilkul sahi.",
        "Haan, theek hai.",
    ),
    "Haan ji, sahi hai.": ("Haan ji, sahi hai.", "Ji haan, theek hai.", "Haan, yahi date."),
}
# Interchangeable Hindi phrasings (same meaning), applied to Devanagari lines.
_HI_PHRASES: tuple[tuple[str, ...], ...] = (
    ("पेमेंट कर दूँगा", "भुगतान कर दूँगा", "पेमेंट कर दूंगा", "पैसे जमा कर दूँगा"),
    ("फोन कीजिए", "कॉल कीजिए", "फ़ोन कर लीजिए"),
    ("बोल रहा हूँ", "बोल रहा हूं", "मैं ही बोल रहा हूँ"),
)
# The same for Hindi written in Roman letters.
_ROMAN_PHRASES: tuple[tuple[str, ...], ...] = (
    ("kar dunga", "kar dunga pakka", "de dunga", "pay kar dunga"),
    ("call karna", "phone karna", "call kar lena"),
    ("bol raha hoon", "bol raha hun", "baat kar raha hoon"),
)
_ROMAN_HINDI_LINE = re.compile(
    r"\b(?:haan|hai|hoon|hun|kar|dunga|ji|nahi|bolo|tak|karna|raha|meri|mera)\b", re.I
)
_HINGLISH_FILLERS = ("Achha, ", "Dekhiye, ", "Arre, ", "Hmm, ")
_HINDI_DAYS = (
    "शून्य एक दो तीन चार पांच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह "
    "अठारह उन्नीस बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस"
).split()
_HI_DECEMBER = re.compile(r"(\d{1,2}) (?:दिसंबर|दिसम्बर)")
_ROMAN_DAYS = {13: "terah", 18: "atharah", 20: "bees", 21: "ikkees", 22: "baees", 25: "pachchees"}

_EN_FILLERS = ("Umm, ", "Okay so, ", "Hmm, ", "Well, ", "Uh, ", "Look, ")
_HI_FILLERS = ("अच्छा, ", "जी, ", "देखिए, ", "हम्म, ")

_DIGIT_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}  # fmt: skip
_FOUR_DIGIT_WORDS = re.compile(
    r"(?<![\w-])((?:(?:zero|one|two|three|four|five|six|seven|eight|nine)[ ,]+){3}"
    r"(?:zero|one|two|three|four|five|six|seven|eight|nine))(?![\w-])",
    re.I,
)
_ORDINAL_WORDS = {
    1: "first", 8: "eighth", 10: "tenth", 13: "thirteenth", 18: "eighteenth",
    20: "twentieth", 21: "twenty-first", 22: "twenty-second",
}  # fmt: skip
_DECEMBER = re.compile(r"\b(the )?(\d{1,2})(?:st|nd|rd|th)?( of)? December\b", re.I)


def _suffix(day: int) -> str:
    if 10 <= day % 100 <= 20:
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")


class Rephraser:
    """Rewrites one borrower line at a time with a per-run random generator."""

    def __init__(self, rng: random.Random | None) -> None:
        self.rng = rng

    def __call__(self, line: str) -> str:
        rng = self.rng
        if rng is None:
            return line
        if line in _POOLS:
            line = rng.choice(_POOLS[line])
        if _DEVANAGARI.search(line):
            line = self._swap(line, _HI_PHRASES)
            line = _HI_DECEMBER.sub(self._hindi_date, line)
            if rng.random() < 0.25:
                line = rng.choice(_HI_FILLERS) + line
            return line
        if _ROMAN_HINDI_LINE.search(line):
            line = self._swap(line, _ROMAN_PHRASES)
            line = re.sub(r"\b(\d{1,2}) December\b", self._roman_date, line, flags=re.I)
            if rng.random() < 0.25:
                line = rng.choice(_HINGLISH_FILLERS) + line[0].lower() + line[1:]
            if rng.random() < 0.25:
                line = re.sub(r"[.,?!]", "", line).lower()
            return line
        line = _DECEMBER.sub(self._date, line)
        if rng.random() < 0.5:
            line = _FOUR_DIGIT_WORDS.sub(self._digits, line)
        if rng.random() < 0.25:
            keep = re.match(r"I\b", line) is not None
            line = rng.choice(_EN_FILLERS) + (line if keep else line[0].lower() + line[1:])
        if rng.random() < 0.25:
            # Speech-to-text style: lowercase, no sentence punctuation.
            line = re.sub(r"[.,?!]", "", line).lower()
        return line

    def _date(self, match: re.Match[str]) -> str:
        assert self.rng is not None
        day = int(match.group(2))
        options = [
            f"{day} December",
            f"December {day}",
            f"the {day}{_suffix(day)} of December",
            f"December {day}{_suffix(day)}",
        ]
        if day in _ORDINAL_WORDS:
            options.append(f"the {_ORDINAL_WORDS[day]} of December")
        return self.rng.choice(options)

    def _swap(self, line: str, groups: tuple[tuple[str, ...], ...]) -> str:
        assert self.rng is not None
        for group in groups:
            for phrase in group:
                if phrase in line:
                    return line.replace(phrase, self.rng.choice(group), 1)
        return line

    def _hindi_date(self, match: re.Match[str]) -> str:
        assert self.rng is not None
        day = int(match.group(1))
        return self.rng.choice(
            (
                f"{day} दिसंबर",
                f"{_HINDI_DAYS[day]} दिसंबर",
                f"{day} दिसम्बर",
                f"दिसंबर की {day} तारीख",
            )
        )

    def _roman_date(self, match: re.Match[str]) -> str:
        assert self.rng is not None
        day = int(match.group(1))
        options = [f"{day} December", f"December {day}"]
        if day in _ROMAN_DAYS:
            options.append(f"{_ROMAN_DAYS[day]} December")
        return self.rng.choice(options)

    @staticmethod
    def _digits(match: re.Match[str]) -> str:
        words = re.split(r"[ ,]+", match.group(1).lower())
        return "".join(_DIGIT_WORDS[word] for word in words)
