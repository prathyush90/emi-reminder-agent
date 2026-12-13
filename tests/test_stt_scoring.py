from emi_agent.evaluation.stt_scoring import normalize_wer_tokens, word_edit_distance


def test_wer_normalization_treats_digit_and_spoken_amount_as_equal() -> None:
    reference = normalize_wer_tokens("I will pay ten thousand rupees")
    hypothesis = normalize_wer_tokens("I will pay 10,000 rupees")

    assert word_edit_distance(reference, hypothesis) == 0


def test_wer_normalization_keeps_wrong_amount_as_an_error() -> None:
    reference = normalize_wer_tokens("I will pay ten thousand rupees")
    hypothesis = normalize_wer_tokens("I will pay fifteen thousand rupees")

    assert word_edit_distance(reference, hypothesis) > 0


def test_wer_normalization_handles_hindi_digit_formatting() -> None:
    reference = normalize_wer_tokens("मैं दस हज़ार रुपये दूँगा")
    hypothesis = normalize_wer_tokens("मैं १०,००० रुपये दूँगा")

    assert word_edit_distance(reference, hypothesis) == 0


def test_hindi_words_are_scored_whole_not_as_fragments() -> None:
    assert normalize_wer_tokens("धन्यवाद, मैं जाँच कर रही हूँ।") == [
        "धन्यवाद",
        "मैं",
        "जांच",  # spelling variants are folded (chandrabindu -> anusvara)
        "कर",
        "रही",
        "हूं",
    ]
    # One wrong word is one error, not one per fragment.
    reference = normalize_wer_tokens("मैं कल पेमेंट कर दूँगा")
    hypothesis = normalize_wer_tokens("मैं कल पेमेंट कर दूंगी")
    assert word_edit_distance(reference, hypothesis) == 1


def test_critical_slots_survive_number_formatting_and_date_order() -> None:
    from emi_agent.evaluation.stt_scoring import critical_slot_matches

    heard = "I can pay 15,000 rupees on December 25th."
    assert critical_slot_matches("amount", "fifteen thousand rupees", heard)
    assert not critical_slot_matches("amount", "fifty thousand rupees", heard)
    assert critical_slot_matches("date", "पच्चीस दिसंबर", "मैं दिसंबर 25 को दूँगा")
    assert not critical_slot_matches("date", "पच्चीस दिसंबर", "मैं दिसंबर 15 को दूँगा")
    # A slot must match whole words: "15" is not inside "150".
    assert not critical_slot_matches("amount", "fifteen", "I owe 150")
