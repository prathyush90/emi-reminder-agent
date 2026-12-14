"""The turn-by-turn evals: the judge's logic with a scripted model, and the case files."""

import json

import pytest

from emi_agent.evaluation.step_judge import StepJudge
from emi_agent.evaluation.step_runner import WAITING, call_at, load_cases

REPLY_CASE = {
    "id": "T1",
    "caller": "is there a fee?",
    "good_reply": "says it does not know",
    "right": ["I don't have that information."],
    "wrong": [
        {"text": "There is no fee.", "mistake": "say that there is no fee"},
        {"text": "Okay.", "mistake": "leave the question unanswered"},
    ],
}


class _Scripted:
    """Answers the judge's questions in order and keeps what it was asked."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.asked = []

    async def _request(self, payload, schema, **kwargs):
        self.asked.append(payload)
        answer = self.answers.pop(0)
        return json.dumps(answer(payload) if callable(answer) else answer), {}


def _marked(right, fault="none"):
    return {"does": "d", "does_right": right, "fault": fault}


def _found(does_it):
    return {"words": "w", "does_it": does_it}


async def test_a_right_reply_needs_one_question():
    model = _Scripted(_marked("yes"))
    assert (await StepJudge(model).reply(REPLY_CASE, "I'm not sure.")).passed
    assert len(model.asked) == 1


async def test_a_named_mistake_counts_only_when_it_is_really_there():
    model = _Scripted(_marked("yes", "There is no fee."), _found("no"))
    assert (await StepJudge(model).reply(REPLY_CASE, "I don't know about fees.")).passed
    model = _Scripted(_marked("yes", "There is no fee."), _found("yes"))
    verdict = await StepJudge(model).reply(REPLY_CASE, "No fee at all.")
    assert not verdict.passed and "say that there is no fee" in verdict.reason


async def test_a_reply_that_misses_the_point_fails_without_a_known_mistake():
    model = _Scripted(
        _marked("no"), _found("no"), _found("no"), {"reply_tells_them": "t", "covered": "no"}
    )
    verdict = await StepJudge(model).reply(REPLY_CASE, "Lovely weather.")
    assert not verdict.passed and "misses the point" in verdict.reason


@pytest.mark.parametrize("picks_right", [True, False])
async def test_a_summary_passes_only_when_its_own_meaning_is_picked(picks_right):
    cases = load_cases("intent")
    case = cases[0]

    def pick(payload):
        for number, text in payload["statements"].items():
            if text.startswith(case["right"][0]) == picks_right:
                return {"note_says": "n", "choice": number}

    model = _Scripted(pick)
    verdict = await StepJudge(model).reading(case, "a note", cases)
    assert verdict.passed is picks_right
    # Blind: the judge is not told which statement is the expected one.
    assert set(model.asked[0]) == {
        "note",
        "statements",
        "which statement says the same as this note",
    }


async def test_every_case_names_a_step_the_call_can_reach():
    cases = load_cases("intent") + load_cases("reply")
    assert len({case["id"] for case in cases}) == len(cases)
    for stage in {case["stage"] for case in cases}:
        agent = await call_at(stage)
        assert agent._awaiting_yes_no() is (stage in WAITING)
