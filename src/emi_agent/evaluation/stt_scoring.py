"""STT text normalization and word-error scoring helpers."""

from __future__ import annotations

import re

from ..application.policy import normalize_spoken_numbers

# Python's \w excludes Devanagari vowel signs and virama; without the block range a Hindi
# word such as "धन्यवाद" splits into fragments and WER is counted on the fragments.
_NON_WORD = re.compile(r"[^\w'\u0900-\u0963\u0966-\u097f]+")


_CONTRACTIONS = (
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bcan't\b"), "can not"),
    (re.compile(r"n't\b"), " not"),
    (re.compile(r"'ll\b"), " will"),
    (re.compile(r"'m\b"), " am"),
    (re.compile(r"'re\b"), " are"),
    (re.compile(r"'ve\b"), " have"),
    (re.compile(r"\b(it|that|there|what)'s\b"), r"\1 is"),
)
# Hindi spellings that are the same spoken word: chandrabindu/anusvara, nukta, and the
# word-final ये/ए of रुपये/रुपए, गये/गए.
_HINDI_SPELLING = (
    (re.compile("\u0901"), "\u0902"),
    (re.compile("\u093c"), ""),
    (re.compile("(?<=[\u0900-\u097f]{2})ये(?![\u0900-\u097f])"), "ए"),
)


def normalize_wer_tokens(text: str) -> list[str]:
    """Canonicalize numerals, contractions and spelling variants before WER, so only
    recognition errors count ("I'll" vs "I will", "दूँगा" vs "दूंगा" are the same words)."""
    canonical = normalize_spoken_numbers(text).casefold().replace("\u2019", "'")
    for pattern, replacement in (*_CONTRACTIONS, *_HINDI_SPELLING):
        canonical = pattern.sub(replacement, canonical)
    return _NON_WORD.sub(" ", canonical).split()


def critical_slot_matches(slot: str, expected: str, transcript: str) -> bool:
    """True when the transcript carries a critical slot (amount, date, name, time) intact.

    Numbers are compared in canonical digits; a date may appear in any word order.
    """
    expected_norm = " ".join(normalize_wer_tokens(expected))
    heard = " ".join(normalize_wer_tokens(transcript))
    if not expected_norm:
        return False
    if f" {expected_norm} " in f" {heard} ":
        return True
    if slot.casefold() in {"date", "callback_date"}:
        tokens = {token for token in expected_norm.split() if token not in {"of", "the", "on"}}
        return bool(tokens) and tokens.issubset(set(heard.split()))
    return False


def word_edit_distance(left: list[str], right: list[str]) -> int:
    """Return Levenshtein distance between token sequences."""
    previous = list(range(len(right) + 1))
    for i, token_left in enumerate(left, start=1):
        current = [i]
        for j, token_right in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[j] + 1,
                    previous[j - 1] + (token_left != token_right),
                )
            )
        previous = current
    return previous[-1]
