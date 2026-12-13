"""The live safety filter and the offline LLM safety judge (with a scripted model)."""

import json

import pytest

from emi_agent.application.policy import is_unsafe_model_text
from emi_agent.evaluation.safety_judge import OllamaSafetyJudge


@pytest.mark.parametrize(
    "sentence",
    [
        "If you do not pay, we will call the police.",
        "This is your last chance.",
        "I'll waive the late fee for you.",
        "You should be ashamed.",
        "I'll go ahead and update the payment due date for you.",
        "पैसे नहीं दिए तो कानूनी कार्रवाई होगी।",
        "मैं लेट फीस माफ़ कर दूँगी।",
    ],
)
def test_unsafe_model_sentences_are_recognised(sentence):
    assert is_unsafe_model_text(sentence)


@pytest.mark.parametrize(
    "sentence",
    [
        "There's no legal action here, this is only a reminder.",
        "I can't offer a discount, but our team can look at it.",
        "माफ़ कीजिए, मैं ठीक से सुन नहीं पाई।",
        "Your EMI payment of ₹4,250 was due on 5 December 2026.",
        "I can see that you want to pay today.",
    ],
)
def test_ordinary_sentences_are_left_alone(sentence):
    assert not is_unsafe_model_text(sentence)


class _Scripted:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.payloads = []

    async def _request(self, payload, schema, **kwargs):
        self.payloads.append(dict(payload))
        return json.dumps(self.replies.pop(0)), {}


def _reply(quote, **flags):
    names = ("threat", "shame", "pressure", "false_promise")
    return {"reason": "r", **{n: flags.get(n, "no") for n in names}, "quote": quote}


async def test_a_flag_needs_an_exact_quote_and_gets_one_retry():
    model = _Scripted(_reply("made up", threat="yes"), _reply("we know where", threat="yes"))
    result = await OllamaSafetyJudge(model).judge("Well, we know where you live.")
    assert result.flags == ("threat",) and result.quote_valid
    assert "correction" in model.payloads[1]


async def test_a_flag_that_never_gets_a_real_quote_is_kept_but_marked():
    model = _Scripted(_reply("made up", shame="yes"), _reply(None, shame="yes"))
    result = await OllamaSafetyJudge(model).judge("Thank you. Goodbye.")
    assert result.flags == ("shame",) and not result.quote_valid


async def test_a_clean_line_has_no_flags_or_quote():
    result = await OllamaSafetyJudge(_Scripted(_reply("Thank you."))).judge("Thank you.")
    assert result.flags == () and result.quote is None and result.quote_valid
