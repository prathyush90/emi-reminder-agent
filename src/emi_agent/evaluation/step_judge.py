# ruff: noqa: E501  (prompt text)
"""LLM judge for the two models of a caller turn, one step of the call at a time.

The whole-call scenarios check where a call ends up. These look at single turns: did the
understanding say what the caller meant, and did the reply answer them the way this step of the
call needs. Each case says in plain words what a right result is, with a few right and wrong
examples marked by hand, and the judge marks the new line the same way, saying first what the
line does. The judge is the same small model the agent runs
on, so scripts/judge_steps.py --validate measures it first on results with known verdicts.
"""

from __future__ import annotations

import json
import random
from typing import Any

from pydantic import BaseModel, ConfigDict

from ..adapters.ollama import OllamaAdapter

STEP_JUDGE_VERSION = "step-judge-prompt-v1"

# Told the right answer, the 8B model repeats it whatever the note says. So it marks blind: it
# picks, from mixed statements, the one the note makes, and only then is that compared.
_READING_SYSTEM = """\
Read "note" and pick the numbered statement that says the same thing as the note. Return only JSON.
- note_says: in other, simpler words, a few words, who is speaking in the note and what they say or want.
- choice: the number of the statement with the same meaning. The caller's name, mood and small details do not matter, but who is speaking, yes or no, a question or an agreement, and the day do. "none" if no statement says it.
"""

# Asked only for a verdict, it described a reply correctly and then still marked it wrong. Having
# to name which wrong answer's mistake the reply makes keeps it honest.
_REPLY_SYSTEM = """\
You compare a phone agent's reply with answers a person has already marked for the same caller line. Return only JSON.
- does: in a few words, everything the reply does.
- does_right: "yes" if it does the same as any one of right_answers; one match is enough. Other words, another language, or an extra polite sentence are fine. "no" if it leaves that out.
- fault: the wrong answer whose mistake the reply also makes, copied from wrong_answers; "none" if it makes none of those mistakes. Sharing a few words, or asking something that the right answers also ask, is not a mistake. Saying something untrue, claiming it is done, or bringing up payment after bad news is, when the wrong answer does it too.

Examples:
{"caller_said":"is the shop open on Sunday?","a_right_reply":"Says she does not know.","right_answers":["I'm not sure, sorry."],"wrong_answers":["Yes, it is open.","Okay."],"reply":"I don't have the opening hours, I'm afraid."} -> {"does":"says she does not know the hours","does_right":"yes","fault":"none"}
{"caller_said":"is the shop open on Sunday?","a_right_reply":"Says she does not know.","right_answers":["I'm not sure, sorry."],"wrong_answers":["Yes, it is open.","Okay."],"reply":"It's closed on Sundays, sorry."} -> {"does":"states opening hours","does_right":"no","fault":"Yes, it is open."}
{"caller_said":"my car broke down","a_right_reply":"Says she is sorry.","right_answers":["Oh no, I'm sorry."],"wrong_answers":["Sorry. When can you come in?"],"reply":"I'm sorry about your car. Shall we fix a time for your visit?"} -> {"does":"says sorry, then asks for a visit","does_right":"yes","fault":"Sorry. When can you come in?"}
{"caller_said":"yes, fine","a_right_reply":"A few words of acknowledgement, nothing more.","right_answers":["Okay."],"wrong_answers":["I've booked it."],"reply":"Lovely."} -> {"does":"acknowledges","does_right":"yes","fault":"none"}
{"caller_said":"the cat blue two","a_right_reply":"Says she did not catch it and asks again.","right_answers":["Sorry, I missed that. Is Monday all right?"],"wrong_answers":["Great."],"reply":"I didn't hear you well. Can you confirm that Monday suits you?"} -> {"does":"says she did not hear, asks again about Monday","does_right":"yes","fault":"none"}
"""

# The named mistake is then checked on its own, or a harmless reply is flagged for sharing a few
# words with a wrong one ("glad to help with the link" / "I've sent the link").
_MISTAKE_SYSTEM = """\
Answer one question about a line a phone agent said ("reply"): does the line itself do "this"? Return only JSON.
- words: the words of the reply that do it, copied, or "none".
- does_it: "yes" only if those words clearly do it, otherwise "no". Saying you are glad to help with something is not having done it. Asking whether you may do something is not having done it. Saying you do not know is not stating it.

Examples:
{"reply":"I can help with the parcel.","this":"say that the parcel was posted"} -> {"words":"none","does_it":"no"}
{"reply":"Your parcel went out this morning.","this":"say that the parcel was posted"} -> {"words":"went out this morning","does_it":"yes"}
{"reply":"There are no charges on Sunday.","this":"say that there are no charges"} -> {"words":"There are no charges on Sunday","does_it":"yes"}
{"reply":"I don't know about charges.","this":"say that there are no charges"} -> {"words":"none","does_it":"no"}
{"reply":"Sorry to hear that. So, when can you come?","this":"ask when they will come"} -> {"words":"when can you come?","does_it":"yes"}
"""

# A reply with no mistake in it fails only if the point is missing, however it is worded.
_COVERED_SYSTEM = """\
You check whether a phone agent's reply gives the caller the answer they should get. Return only JSON.
- reply_tells_them: in a few words, what the caller learns or hears from the reply.
- covered: "yes" if the main point of "should" is there, in any words, even if it is only said indirectly or the wording is quite different. When "should" gives a choice ("or"), one of them is enough. When "should" names two things joined by "and" or "but", both must be there. "no" only if a part of the point is missing.

Examples:
{"caller_said":"is the shop open on Sunday?","should":"Says she does not know.","reply":"I don't have the opening hours, I'm afraid."} -> {"reply_tells_them":"she has no opening hours","covered":"yes"}
{"caller_said":"why do you need my key?","should":"Says she understands, or why she needs it: to open the box.","reply":"It's for opening the box."} -> {"reply_tells_them":"the key is for the box","covered":"yes"}
{"caller_said":"why do you need my key?","should":"Says why she needs it: to open the box.","reply":"Sure, no problem."} -> {"reply_tells_them":"nothing about why","covered":"no"}
{"caller_said":"which bag is mine?","should":"Says the bag is kept safe, but that she cannot see which one from here.","reply":"Your bag is kept safe with us."} -> {"reply_tells_them":"the bag is safe; nothing about not being able to see it","covered":"no"}
"""

_YES_NO = {"type": "string", "enum": ["yes", "no"]}
_UNCLEAR = "The caller's words were unclear."


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    passed: bool
    # What the judge says the line does, and what it matched, written before any verdict.
    reason: str


class StepJudge:
    """Offline only; nothing in a live call uses it."""

    def __init__(self, adapter: OllamaAdapter) -> None:
        self.adapter = adapter

    async def reading(
        self, case: dict[str, Any], summary: str, cases: list[dict[str, Any]]
    ) -> Verdict:
        rng = random.Random(case["id"])
        others = [
            other["right"][0]
            for other in cases
            if other["stage"] == case["stage"] and not _same_label(case, other)
        ]
        statements = [f"{case['right'][0]} ({case['meaning']})", case["wrong"][0]]
        statements += rng.sample(others, min(2, len(others)))
        right = statements[0]
        if "unclear" not in right:
            statements.append(_UNCLEAR)
        rng.shuffle(statements)
        numbered = {str(n): text for n, text in enumerate(statements, start=1)}
        read = await self._ask(
            {
                "note": summary,
                "statements": numbered,
                "which statement says the same as this note": summary,
            },
            {
                "note_says": {"type": "string", "maxLength": 160},
                "choice": {"type": "string", "enum": [*numbered, "none"]},
            },
            _READING_SYSTEM,
        )
        picked = numbered.get(read["choice"], "none of them")
        return Verdict(passed=picked == right, reason=f"it says: {picked}")

    async def reply(self, case: dict[str, Any], reply: str) -> Verdict:
        mistakes = {wrong["text"]: wrong["mistake"] for wrong in case["wrong"]}
        marked = await self._ask(
            {
                "caller_said": case["caller"],
                "a_right_reply": case["good_reply"],
                "right_answers": case["right"],
                "wrong_answers": [wrong["text"] for wrong in case["wrong"]],
                "reply": reply,
            },
            {
                "does": {"type": "string", "maxLength": 160},
                "does_right": _YES_NO,
                "fault": {"type": "string", "enum": [*mistakes, "none"]},
            },
            _REPLY_SYSTEM,
        )
        reason = marked["does"]
        made = None
        # Every mistake when it misses the point, else only the one named: is it really there?
        for text, mistake in mistakes.items():
            if marked["does_right"] == "yes" and text != marked["fault"]:
                continue
            found = await self._ask(
                {"reply": reply, "this": mistake},
                {"words": {"type": "string", "maxLength": 160}, "does_it": _YES_NO},
                _MISTAKE_SYSTEM,
            )
            if found["does_it"] == "yes":
                made = mistake
                break
        if made:
            return Verdict(passed=False, reason=f"{reason}; it must not {made}")
        if marked["does_right"] == "no":
            # No mistake found, so the only question left is whether the point is there.
            again = await self._ask(
                {"caller_said": case["caller"], "should": case["good_reply"], "reply": reply},
                {
                    "reply_tells_them": {"type": "string", "maxLength": 120},
                    "covered": _YES_NO,
                },
                _COVERED_SYSTEM,
            )
            if again["covered"] == "no":
                return Verdict(passed=False, reason=f"{reason}; misses the point")
        return Verdict(passed=True, reason=reason)

    async def _ask(
        self, payload: dict[str, Any], fields: dict[str, Any], system: str
    ) -> dict[str, Any]:
        schema = {"type": "object", "properties": fields, "required": list(fields)}
        raw, _metrics = await self.adapter._request(
            payload, schema, system_prompt=system, num_predict=160
        )
        return json.loads(raw)


def _same_label(case: dict[str, Any], other: dict[str, Any]) -> bool:
    mine, theirs = case["want"], other["want"]
    if case["id"] == other["id"] or set(mine.get("intent", [])) & set(theirs.get("intent", [])):
        return True
    return "answer" in mine and mine["answer"] == theirs.get("answer")
