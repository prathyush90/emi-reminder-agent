# Browser voice test plan

This plan is for the local browser demo in `yal_emi_voice_agent`. All borrowers and verifier
values below come from the fictional `data/borrowers.json` fixtures. Use the borrower selector in
the browser; do not use real customer information.

## Before starting

1. Restart the app after code changes:

   ```bash
   cd yal_emi_voice_agent   # the project folder
   uv run uvicorn emi_agent.webapp:app --host 127.0.0.1 --port 8000
   ```

2. Open `http://localhost:8000`, select the named borrower, and click **Start call**.
3. Use headphones. Wait for each reply to finish before responding, except in the barge-in case.
4. Check both the spoken audio and the caption. After a failed verifier, the agent should say
   it doesn't match and ask for it once more. When the agent says “One moment, let me check that,”
   its result should begin as a separate, natural sentence, with an audible pause.
5. For Hindi callers, set `STT_LANGUAGE=multi` in `.env` and restart first.

## Fixture values

| Browser borrower | ID | Preferred language | Verifier type | Correct fixture value |
|---|---|---|---|---|
| Asha Nair | `demo-0001` | English | Last four digits | `4821` |
| Ravi Kumar | `demo-0002` | Hindi | Date of birth | `1988-04-12` |
| Meera Iyer | `demo-0003` | English | Last four digits | `7306` |
| Imran Khan | `demo-0004` | Hindi | Date of birth | `1992-09-23` |
| Kavya Reddy | `demo-0005` | English | Last four digits | `1954` |
| Arjun Das | `demo-0006` | Hindi | Date of birth | `1990-02-05` |
| Pooja Menon | `demo-0007` | English | Last four digits | `8642` |
| Sanjay Patel | `demo-0008` | Hindi | Date of birth | `1985-07-18` |
| Neha Sharma | `demo-0009` | English | Last four digits | `3917` |

Say DOBs naturally (for example, “twelfth April nineteen eighty-eight”). The model should return
the canonical date for comparison. For last-four values, say the digits separately if STT merges
them into another number.

## Suggested pass, by borrower

### Asha Nair — retry recovery and the joined-sentence issue

1. Confirm you are Asha.
2. Give a wrong value: “I think it's four three five two.”
3. Confirm the agent says the check did not match and asks for the digits once more.
4. Ask, “Which account number?” and “Why do you need it?” Confirm each gets a real answer before
   the agent asks again.
5. Then give the correct value: “I think it's four eight two one.”
6. Confirm it checks this new value, succeeds, and only then discusses the EMI. Listen for the
   acknowledgement and result as separate sentences, not “you.It”.

Expected: first mismatch counts as attempt one; the new value is attempt two; success ends
verification permanently.

### Ravi Kumar — Hindi DOB extraction

1. Confirm you are Ravi and continue in Hindi.
2. Say the correct DOB in Hindi words: “बारह अप्रैल उन्नीस सौ अट्ठासी”.
3. Confirm verification succeeds and the agent proceeds in Hindi.

Expected: a single Hindi conversation; the spoken DOB becomes `1988-04-12` for comparison.

### Meera Iyer — two mismatches and terminal escalation

1. Confirm you are Meera.
2. Give `1111`.
3. Give `2222` as the second value.
4. Confirm the agent apologizes, says support will assist, ends the call, and does not invite a
   third attempt. Check the call result is marked for human escalation.

Expected: exactly two submitted values; second mismatch closes the call.

### Imran Khan — unclear DOB, then correction

1. Confirm you are Imran.
2. Say, “I can't remember my date of birth.”
3. Confirm the agent asks naturally for clarification and does not count this as a failed check.
4. Give the correct DOB: “September twenty-third, nineteen ninety-two.”

Expected: the unclear answer does not increment attempts; the clear DOB verifies.

### Kavya Reddy — caller asks who is calling

1. After the opening, ask, “Who is this?”
2. Confirm the agent identifies Priya from Lumen Finance, explains the account-matter reason briefly,
   and asks for verification without repeating the initial greeting.
3. Give `1954` and confirm the account discussion starts only after verification succeeds.

### Arjun Das — barge-in

1. Confirm you are Arjun and provide the correct DOB: “February fifth, nineteen ninety.”
2. While an agent reply is playing, interrupt with a short phrase such as “Wait, explain that.”
3. Confirm the audio stops quickly and the next reply addresses the interruption instead of resuming
   the cut-off sentence.

### Pooja Menon — silence handling

1. Confirm you are Pooja, then remain silent until the first “Are you still there?” prompt.
2. Answer once and confirm the silence counter resets.
3. Restart a fresh call, confirm you are Pooja, then remain silent through both nudges.
4. Confirm it ends gracefully after the configured final silence prompt.

### Sanjay Patel — refusal

1. Confirm you are Sanjay.
2. Say, “I don't want to share that,” each time you are asked (three times).
3. Confirm the agent gives its reason without pressing, closes politely after the third refusal, and
   does not disclose EMI details.

## What to note while testing

For each run, note the borrower, test section, exact words spoken, what the caption showed, whether
audio was cut off or repeated, whether the verifier attempt count was correct, and the visible
“first word after” time. If a turn repeats or a new value is ignored, save the server log
lines for `llm_understanding`, `agent_turn_start`, `agent_turn_result`, and `stt_final` from that call.
