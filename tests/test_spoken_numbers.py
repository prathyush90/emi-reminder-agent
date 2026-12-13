import pytest

from emi_agent.application.spoken_numbers import (
    says_fewer_than_four_digits,
    spoken_four_digit_groups,
)


def test_english_digit_runs_become_digits_and_short_runs_stay_words():
    from emi_agent.application.spoken_numbers import hindi_number_words_to_digits

    assert hindi_number_words_to_digits("fine seven three zero six") == "fine 7 3 0 6"
    assert hindi_number_words_to_digits("it's five, zero, seven, two") == "it's 5 0 7 2"
    assert hindi_number_words_to_digits("one or two days") == "one or two days"
    assert hindi_number_words_to_digits("in two three days") == "in two three days"


@pytest.mark.parametrize(
    ("text", "groups"),
    [
        ("Sure. Sure. It's four eight two one. Sorry.", ["4821"]),
        ("It's 4821.", ["4821"]),
        ("48 21", ["4821"]),
        ("Four. Eight. Two. One.", ["4821"]),
        ("चार आठ दो एक", ["4821"]),
        ("not 3657, sorry. It's four eight two one", ["3657", "4821"]),
        ("four eight two", []),  # too short: nothing to check
        ("four eight two one five", []),
        ("I don't share that on calls", []),
    ],
)
def test_four_digit_groups_are_read_from_the_callers_words(text, groups) -> None:
    assert spoken_four_digit_groups(text) == groups


@pytest.mark.parametrize(
    ("text", "short"),
    [
        ("It's four eight", True),
        ("चार आठ", True),
        ("four eight two one", False),
        ("double four two one", False),
        ("forty eight twenty one", False),
        ("which account number?", False),
    ],
)
def test_half_a_number_is_recognised(text, short) -> None:
    assert says_fewer_than_four_digits(text) is short
