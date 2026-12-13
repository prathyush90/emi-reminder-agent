"""The Hindi Flux voice reads digits in Hindi; English speech text must spell numbers out."""

import pytest

from emi_agent.application.formatters import number_to_indian_english, speech_text


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        (
            "You have an upcoming EMI of ₹4,250 due on 5 December 2026.",
            "You have an upcoming EMI of four thousand two hundred and fifty rupees "
            "due on fifth December twenty twenty-six.",
        ),
        (
            "Your EMI of ₹1,25,000.50 was due on December 3rd.",
            "Your EMI of one lakh twenty-five thousand rupees and fifty paise "
            "was due on December third.",
        ),
        (
            "Rs. 1,899 or 1,899 rupees",
            "one thousand eight hundred and ninety-nine rupees or "
            "one thousand eight hundred and ninety-nine rupees",
        ),
        (
            "Call at 10:30 AM or 4:05 PM on 21 Dec",
            "Call at ten thirty AM or four oh five PM on twenty-first Dec",
        ),
        (
            "Born 1988, 2005 and 2000",
            "Born nineteen eighty-eight, two thousand five and two thousand",
        ),
        ("ref 004821", "ref zero zero four eight two one"),
        ("No numbers here.", "No numbers here."),
    ],
)
def test_english_numbers_are_spelled_for_tts(text, spoken):
    assert speech_text(text) == spoken


def test_hindi_text_is_left_for_the_hindi_voice():
    text = "धन्यवाद। ₹1,899 का भुगतान 3 दिसंबर 2026 को देय था।"
    assert speech_text(text) == text


@pytest.mark.parametrize(
    ("n", "words"),
    [
        (0, "zero"),
        (19, "nineteen"),
        (105, "one hundred and five"),
        (100000, "one lakh"),
        (12345678, "one crore twenty-three lakh forty-five thousand six hundred and seventy-eight"),
    ],
)
def test_indian_number_words(n, words):
    assert number_to_indian_english(n) == words


def test_phrase_the_voice_spells_out_is_reworded_for_speech_only():
    assert speech_text("Thank you for your time. Goodbye.") == "Thanks for your time. Goodbye."
    assert speech_text("Okay, thank you for your time.") == "Okay, thanks for your time."
    assert speech_text("Thank you for letting me know.") == "Thank you for letting me know."
