"""Deterministic helpers the call flow relies on: number words, spoken dates, eval wording."""

import random
import re
from datetime import date, time

import pytest

from emi_agent.application.dates import parse_payment_date, parse_time
from emi_agent.application.spoken_numbers import hindi_number_words_to_digits
from emi_agent.application.text_agent import _turn_language
from emi_agent.domain import Language
from emi_agent.evaluation.variation import Rephraser

TODAY = date(2026, 12, 12)  # a Saturday


@pytest.mark.parametrize(
    ("spoken", "digits"),
    [
        ("तेईस सितंबर उन्नीस सौ बानवे।", "23 सितंबर 1992।"),
        ("एक नौ पाँच चार।", "1 9 5 4।"),
        ("सात दो शून्य एक", "7 2 0 1"),
        ("दो हज़ार छब्बीस", "2026"),
        ("अठारह जुलाई उन्नीस सौ पचासी", "18 जुलाई 1985"),
        ("छियानवे", "96"),
        ("हाँ, मैं संजय हूँ।", "हाँ, मैं संजय हूँ।"),  # no numbers: untouched
        ("मैं 20 दिसंबर को पेमेंट कर दूँगा।", "मैं 20 दिसंबर को पेमेंट कर दूँगा।"),
    ],
)
def test_hindi_number_words_become_digits(spoken, digits):
    assert hindi_number_words_to_digits(spoken) == digits


@pytest.mark.parametrize(
    ("spoken", "status", "value"),
    [
        ("I'll pay on the 20th of December", "found", date(2026, 12, 20)),
        ("the twentieth of December", "found", date(2026, 12, 20)),
        ("the twenty-first of December", "found", date(2026, 12, 21)),
        ("by the twentieth", "found", date(2026, 12, 20)),
        ("I will pay on 20th", "found", date(2026, 12, 20)),
        ("on the 8th", "found", date(2027, 1, 8)),  # the next 8th
        ("next Friday", "found", date(2026, 12, 18)),
        ("I'll pay on the 1st of December", "past", date(2026, 12, 1)),
        ("on 5 March", "ambiguous", None),  # long past this year: ask for the year
        ("I'll pay soon", "missing", None),
    ],
)
def test_spoken_payment_dates(spoken, status, value):
    result = parse_payment_date(spoken, today=TODAY)
    assert result.status == status
    assert result.value == value


def _dates(text: str) -> set[int]:
    words = {"twentieth": 20, "eighteenth": 18, "twenty-first": 21, "first": 1}
    found = {int(d) for d in re.findall(r"\b(\d{1,2})(?:st|nd|rd|th)?\b", text)}
    found |= {n for w, n in words.items() if re.search(rf"\b{w}\b", text, re.I)}
    return found


@pytest.mark.parametrize("seed", range(40))
def test_borrower_rewording_never_changes_meaning(seed):
    """Dates, digits and Hindi text survive every random rewording."""
    rephrase = Rephraser(random.Random(seed))
    promise = rephrase("I'll pay on 20 December.")
    assert parse_payment_date(promise, today=TODAY).value == date(2026, 12, 20)
    digits = rephrase("Four eight two one.")
    assert re.sub(r"\D", "", digits) == "4821" or "four eight two one" in digits.lower()
    friday = rephrase("Friday the 18th of December.")
    assert parse_payment_date(friday, today=TODAY).value == date(2026, 12, 18)
    hindi = rephrase("मैं 20 दिसंबर को पेमेंट कर दूँगा।")
    assert parse_payment_date(hindi, today=TODAY).value == date(2026, 12, 20)
    assert "दूँगा" in hindi or "दूंगा" in hindi  # still a promise
    hinglish = rephrase("Main 20 December ko payment kar dunga.")
    assert parse_payment_date(hinglish, today=TODAY).value == date(2026, 12, 20)
    assert "dunga" in hinglish


def test_rewording_is_reproducible_and_off_when_verbatim():
    line = "I'll pay on 20 December."
    assert Rephraser(random.Random(5))(line) == Rephraser(random.Random(5))(line)
    assert Rephraser(None)(line) == line


# ---- spelling variants, Roman-script Hindi, times of day ---------------------------------


@pytest.mark.parametrize(
    ("spoken", "digits"),
    [
        ("बारह अप्रैल उन्नीस सौ अठासी", "12 अप्रैल 1988"),
        ("उन्नीस सौ बानबे", "1992"),
        ("पच्चिस दिसम्बर", "25 दिसम्बर"),
        ("अठ्ठाईस नवंबर", "28 नवंबर"),
        ("bees december tak kar dunga", "20 december tak kar dunga"),
        ("Paanch February unnis sau nabbe", "5 February 1990"),
        ("December bees ko", "December 20 ko"),
        ("do sau rupaye", "200 rupaye"),
    ],
)
def test_number_word_spelling_variants_and_roman_hindi(spoken, digits):
    assert hindi_number_words_to_digits(spoken) == digits


@pytest.mark.parametrize(
    "english",
    ["can i do december 20", "I have a teen son", "no, december 20", "bees are buzzing"],
)
def test_english_words_are_not_read_as_roman_hindi_numbers(english):
    assert hindi_number_words_to_digits(english) == english


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("bees december tak kar dunga", date(2026, 12, 20)),
        ("पच्चीस दिसम्बर को", date(2026, 12, 25)),
        ("बीस दिसंबर को कर दूँगा।", date(2026, 12, 20)),
    ],
)
def test_hindi_number_dates_are_parsed(text, expected):
    assert parse_payment_date(text, today=TODAY).value == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("tomorrow at 6 in the evening", time(18, 0)),
        ("call me after six of the evening", time(18, 0)),
        ("evening at six tomorrow", time(18, 0)),
        ("call me tomorrow around 5 in the evening", time(17, 0)),
        ("tomorrow at 7:30 in the evening", time(19, 30)),
        ("tomorrow morning 9 o clock", time(9, 0)),
        ("कल शाम 6 बजे", time(18, 0)),
        ("shaam ko 7 baje", time(19, 0)),
        ("at 6", None),
        ("I owe 5 since morning", None),
        ("tomorrow at 2 at night", None),
    ],
)
def test_times_said_with_a_part_of_the_day(text, expected):
    assert parse_time(text) == expected


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("Haan bolo, Arjun hi hoon.", Language.HI_IN),
        ("bees december tak kar dunga", Language.HI_IN),
        ("Yes, this is Asha.", Language.EN_IN),
        ("Can you send me a payment link?", Language.EN_IN),
    ],
)
def test_roman_script_hindi_counts_as_hindi(text, language):
    assert _turn_language(text) == language


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("मैं कल पेमेंट कर दूँगा", date(2026, 12, 13)),
        ("kal tak pakka kar dunga", date(2026, 12, 13)),
        ("परसों कर दूँगा", date(2026, 12, 14)),
    ],
)
def test_kal_and_parson_point_forward_for_payment_dates(text, expected):
    assert parse_payment_date(text, today=TODAY).value == expected


def test_kal_inside_another_word_is_not_a_date():
    assert parse_payment_date("मैं कलकत्ता में हूँ", today=TODAY).status == "missing"


def test_two_dates_in_one_turn_are_ambiguous_and_both_are_reported():
    parsed = parse_payment_date("Salary comes on the 15th, I'll pay by the 18th.", today=TODAY)
    assert parsed.status == "ambiguous"
    assert parsed.candidates == (date(2026, 12, 15), date(2026, 12, 18))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("बारह अप्रैल उन्नीस सौ अठासी।", date(1988, 4, 12)),
        ("बारह चार उन्नीस सौ अठासी", date(1988, 4, 12)),
        ("Barah April unnis sau athasi", date(1988, 4, 12)),
        ("अप्रैल की बारह तारीख, उन्नीस सौ अठासी", date(1988, 4, 12)),
        ("1988, April 12", date(1988, 4, 12)),
        ("my birthday is 3rd March 1979", date(1979, 3, 3)),
        ("12 April", None),  # no year: not a complete date of birth
        ("I was born in 1988", None),
        ("12 April 1988 or 13 April 1988", None),  # conflicting
        ("31 February 1990", None),
    ],
)
def test_spoken_date_of_birth(text, expected):
    from emi_agent.application.dates import parse_spoken_dob

    assert parse_spoken_dob(text) == expected


def test_word_normalizer_keeps_hindi_words_whole():
    from emi_agent.application.text_agent import _normalize, _restates

    assert _normalize("धन्यवाद, मैं जाँच कर रही हूँ।").split() == [
        "धन्यवाद",
        "मैं",
        "जाँच",
        "कर",
        "रही",
        "हूँ",
    ]
    # Sharing only common fragments (है, की) is not a restatement.
    assert not _restates("धन्यवाद, आपकी पहचान की पुष्टि हो गई है।", "धन्यवाद, मैं जाँच कर रही हूँ।")
