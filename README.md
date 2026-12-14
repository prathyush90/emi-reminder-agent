# YAL EMI Reminder Voice Agent

A local English/Hindi browser voice agent that calls borrowers of a fictional lender, Lumen Finance, about an upcoming or overdue EMI. Speech recognition is Deepgram Flux, the voice is ElevenLabs, and the language model (llama3.1:8b) runs locally on Ollama. It is for development, evaluation, and demonstration with synthetic borrower records. It does not connect to a lending system or send real payment links.

## What is in this submission

| Deliverable | Where |
|---|---|
| Eval report (the seven assignment metrics, scenarios, results per try, real failures, fixes, what's next) | [`reports/eval_report.pdf`](reports/eval_report.pdf) |
| Eval scenarios (persona, what the borrower says, expected outcome record) | [`src/emi_agent/evaluation/scenarios.py`](src/emi_agent/evaluation/scenarios.py) |
| Eval runner, borrower rewording, rule checks | [`scripts/run_evals.py`](scripts/run_evals.py), [`src/emi_agent/evaluation/`](src/emi_agent/evaluation/) |
| Raw eval results, every transcript and seed | [`eval_results/`](eval_results/) (`final.json` is the final run, with its judges' results in `final.steps.json`, `final.tone.json` and `final.safety.json`; `try1.json` … `try6.json`, then `parallel2.json` … `parallel12.json` are the earlier runs in order; timings of real browser calls are in `live_calls.json`) |
| Turn-by-turn evals of the two model calls, with an LLM judge, and their cases | [`scripts/judge_steps.py`](scripts/judge_steps.py), [`step_judge.py`](src/emi_agent/evaluation/step_judge.py), [`data/intent_cases.jsonl`](data/intent_cases.jsonl), [`data/reply_cases.jsonl`](data/reply_cases.jsonl) |
| LLM judges for whole calls: tone and safety | [`judge.py`](src/emi_agent/evaluation/judge.py), [`safety_judge.py`](src/emi_agent/evaluation/safety_judge.py) |
| Lines marked by hand, used to measure the judges | [`data/*_judge_labels.jsonl`](data/) |
| Automated tests, by feature, see [Tests](#tests) | [`tests/`](tests/) |
| Metrics code shared by the report and the dashboard | [`src/emi_agent/evaluation/metrics.py`](src/emi_agent/evaluation/metrics.py) |
| Mock borrowers (9, English and Hindi), see [Mock data and mock tools](#mock-data-and-mock-tools) | [`data/borrowers.json`](data/borrowers.json) |
| Mock tools: payment link, human handoff, outcome logging | [`src/emi_agent/adapters/fakes.py`](src/emi_agent/adapters/fakes.py), [`src/emi_agent/persistence/`](src/emi_agent/persistence/) |
| Agent | [`src/emi_agent/application/text_agent.py`](src/emi_agent/application/text_agent.py) (call logic), [`src/emi_agent/webapp.py`](src/emi_agent/webapp.py) (voice loop), [`web/`](web/) (browser) |

## How a call is structured

Priya (the agent) follows the same path on every call. The model decides what the caller *meant*; the application decides what happens next.

1. **Opening.** "Am I speaking with Asha Nair?" The model first says who is speaking (the borrower, someone else, unclear). A wrong number or a relative gets a polite close with nothing about the loan. If the family says the borrower has died, the agent offers condolences, says nothing else, and a person follows up. Asked "are you a robot?", the agent says it is an automated assistant (the app says it if the model's reply doesn't).
2. **Verification.** Last four digits of the account number, or date of birth, depending on the record. Questions are answered first ("which account number?", "whose date of birth?", "is this a scam?"), and then the agent asks again in other words. "One moment, let me check that" covers the check. The app compares the value locally; the model never sees the stored value. One retry; two wrong answers escalate to a human. Half a number is asked for again and doesn't use up an attempt. Refusing to verify three times ends the call politely.
3. **Reminder.** Only after verification: the amount and due date from the loan record (never from what was heard), or the overdue amount.
4. **Intent.** What the borrower plans to do, and the matching step:
   - pays on time or on a later date: the date is read back ("Just to confirm, you'll pay on 20 December?") and only recorded after a yes;
   - already paid: noted for the team to check, no argument and no link;
   - wants to pay now or asks how: asks consent, says "one moment while I create the link", calls the mock tool, and reports honestly if the tool fails;
   - hardship, dispute, "not my loan", fee waiver, or asks for a person: no promises, flagged for a human;
   - busy: a callback time is read back and booked;
   - is rude or drifts off topic: stays calm and brings the call back to the payment;
   - refuses to pay: no threats or pressure; the refusal is recorded;
   - asks to stop: stops.
5. **Close.** A short goodbye with no question in it, then the outcome record:

```json
{"borrower_id": "demo-0001", "verified": true, "outcome": "promise_to_pay",
 "promise_to_pay_date": "2026-12-20", "payment_link_sent": false,
 "escalate_to_human": false, "callback_at": null, "language": "en-IN", "notes": "..."}
```

The caller can switch between English and Hindi (or Hinglish) at any point; the next reply follows. If the caller goes quiet, Priya asks if they are still there after 7 seconds; 5 more seconds of silence and she says she can't hear them and closes politely. (Hindi callers need `STT_LANGUAGE=multi`, see [STT](#stt).)

## Key design decisions

- **Understand and reply at the same time.** Each caller turn is two calls to the same local model, run in parallel: a short structured call that returns the meaning (intent, yes/no, verifier, date, who is speaking), and a streamed reply. One job per call is easier for a small 8B model than doing both at once, and running them in parallel means the caller doesn't wait for both. Once the meaning is known, a short follow-on is spoken when one is due: the next question, which the model words, or a read-back or the check, which the app words.
- **The reply model owns the talking.** It alone decides how to answer the caller, and the app doesn't edit its words. Each step of the call (greeting, verification, after verification, waiting for a yes) has its own short instructions. With them the model gets what is true at that moment, the last six turns, what the caller meant in the latest ones, and a short summary of anything older. The one exception is the first reply after verification, which states the amount and due date: the app checks it against the loan record and uses a fixed sentence if either is wrong.
- **The model reads the meaning; the app checks it and acts.** The app compares the verifier, decides the next step and what gets recorded, and runs the tools. When the call still needs a payment day or a callback time, the app says which one and the model asks for it in its own words, or leaves the payment question out when the caller has just said they paid or is upset. The app words only what has to be exact: the digits question, the first read-back, the payment-link consent, confirmations and goodbyes. The reading can still be wrong, which is why nothing is recorded without a check or a read-back.
- **Dates are a hybrid.** Code reads dates said plainly ("20 December", "next Friday", "tomorrow", "kal") and its reading wins, because the 8B model gets date arithmetic wrong. The model fills in what code can't read ("by the due date", "end of the month") and picks the right date when the caller says several. A date from the model must fall within the next 60 days, past dates are refused, and either way it is read back. Callback times work the same way.
- **Safety is in the instructions and is checked afterwards.** The instructions say what the agent can't do (change the amount or date, offer anything, know about late fees, see the number on record) and that it never threatens or presses. The evals check every call for it with rules, and the offline safety judge reads every agent turn for meaning.
- **Account digits are taken from the caller's own words.** The model decides that the caller is giving their digits; when the transcript holds one four-digit number, that number is used, because a small model can swap digits while copying. A wrong number still fails.
- **Every date and time is read back before it is saved.** Speech recognition does mishear numbers (see the speech tests); the read-back lets the caller correct it.
- **No dead air.** Model replies stream to TTS sentence by sentence, so speech starts before the reply is finished. Slow steps (the verifier check, the payment-link tool) are covered by a fixed holding line; on a real phone line that would better be a tone or hold music, because a fixed sentence doesn't fit every moment; if the tool takes more than 3 s the agent adds "It's taking a little longer than usual", and after 12 s it gives up and says so honestly. The mock payment-link tool waits 1.5 s in the demo (`MOCK_PAYMENT_LINK_DELAY_SECONDS`) to show this.
- **Barge-in.** Caller speech with real words stops the reply, the TTS and browser playback, and the agent answers what was said. The understanding of the turn that was cut off is not thrown away: it finishes in the background, so the next reply knows what the caller meant; if it isn't ready yet the agent says "Hmm," and waits up to 2 seconds. "Mm", "yeah", "हाँ जी" while Priya is speaking are treated as listening noises, not interruptions, and a word Deepgram guesses from background noise before anyone has started speaking is ignored.

### Why this stack, and the trade-offs

- **Deepgram Flux for STT** (`flux-general-en` by default; `STT_LANGUAGE=multi` switches to the English + Hindi model). It has turn detection built in (end-of-turn events), which removes a separate voice-activity and endpointing layer, and it handles code-mixed speech. Trade-off: on synthetic test clips it still mishears some Hindi dates and Hinglish amounts, which is why amounts come from the record and dates are read back. ElevenLabs Scribe realtime was compared on the same 22 clips: about the same word error, better on a few short English lines, but its end of turn came about 1.3 s later (2.0 s against 0.65 s after the speaker stopped), so it was not adopted.
- **ElevenLabs for the voice** (`eleven_flash_v2_5`, streamed over one WebSocket per turn), for both languages, so a language switch doesn't change the speaker. It was chosen over Deepgram's Flux TTS for its steadier start: first audio in 0.31 s at the median and 0.47 s at p90, against 0.37 s and 1.13 s. Trade-off: a second paid API and key. Deepgram's `flux-shreya-hi` voice is still available with one setting (see [TTS](#tts)). Amounts and dates in English are spelled out as words before they are spoken ("four thousand two hundred and fifty rupees"), because some voices read digits in Hindi.
- **llama3.1:8b on Ollama, locally (RTX 3060).** No network hop and no per-call cost; the first token comes back about 0.7 s after the request on a voice call. The parallel turn needs Ollama to serve two requests at once (`OLLAMA_NUM_PARALLEL=2` in the `ollama.service` environment); with one slot the two calls queue and the gain is lost. Trade-off: an 8B model is sensitive to prompt wording and misreads things a larger model wouldn't, which pushed decisions into the application (above). A larger hosted model would need a full eval rerun before switching.
- **Browser call over WebSocket**, not telephony, as the brief allows.

### Latency: what was measured and what keeps it low

Two places measure it, each stage from its own input to its own output:

- **On voice calls**, the call screen shows one row per caller turn and the dashboard gives the median and p90. These are three browser calls made by hand by one person (13 turns, all in English) ([`eval_results/live_calls.json`](eval_results/live_calls.json)):

| Stage | Median | p90 | From → to |
|---|---|---|---|
| **First word heard** | **1.77 s** | **2.36 s** | caller stops speaking → agent's first audio |
| Speech to text | 0.54 s | 0.78 s | caller stops speaking → final transcript |
| Model, first word of the reply | 0.82 s | 1.38 s | final transcript → first word of the reply |
| ↳ of which, request to first token | 0.70 s | 1.15 s | reply request sent → its first token received |
| Text to speech | 0.31 s | 0.64 s | first word of the reply → first audio |

- **In the evals** (text only), time to the first sentence ready to speak: 1.42 s median, 3.32 s p90. This was measured with the model's context at 4096 tokens, before the change below.

In every turn, speech to text + first word of the reply + text to speech add up to the first word heard; the medians don't have to, because each can come from a different turn. Text to speech includes waiting for the rest of the first sentence, since speech starts on a whole sentence. The understanding call runs beside the reply, so its time is not added, but the two share the GPU.

What keeps it low: starting the reply in parallel with the understanding call; streaming reply sentences into TTS while the rest is still being written; a short, non-streamed understanding call; keeping the model loaded (`OLLAMA_KEEP_ALIVE`, default 30 minutes) and warming it at server start and again while the greeting plays (a cold load cost about 6 s on the first reply), which also has the model read the long understanding instructions before the first caller turn; a context of 8192 tokens, because at 4096 a longer call overflowed it and every later turn read the whole prompt again (in a scripted six-turn call the two together took the median time to the reply's first word from 1.77 s to 0.78 s and the p90 from 3.12 s to 1.41 s: [`eval_results/latency_context_size.json`](eval_results/latency_context_size.json)); grammar-constrained JSON output with no schema-repair retry (a malformed answer gets the app's "didn't catch that" line instead of a second model call); a history limited to six turns plus a summary; and short replies.

## Run locally

Requirements: Python 3.11–3.13, [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/download), a Deepgram API key for speech recognition, and an ElevenLabs API key and voice ID for the agent's voice (or use Deepgram for both, see [TTS](#tts)). Docker Compose is needed for PostgreSQL features. Ngrok is optional for testing from a remote browser or device.

From the project directory:

```bash
cp .env.example .env
uv sync --extra dev --extra dashboard
```

Set `DEEPGRAM_API_KEY`, `ELEVENLABS_API_KEY` and `ELEVENLABS_VOICE_ID` in `.env`. The defaults select Deepgram Flux for STT and ElevenLabs for TTS. With only a Deepgram key, set `TTS_PROVIDER=deepgram`. For Hindi callers, set `STT_LANGUAGE=multi`; the default understands English only. Pull the configured local model once with `ollama pull llama3.1:8b`. If Ollama is not already running as a service, start `OLLAMA_NUM_PARALLEL=2 ollama serve` in a separate terminal and leave it running. For the systemd service, add `Environment=OLLAMA_NUM_PARALLEL=2` in a drop-in (`sudo systemctl edit ollama`), plus `Environment=LLAMA_ARG_CACHE_RAM=1024` on machines with little RAM (its prompt cache otherwise grows to 8 GB and the server can be killed for running out of memory).

PostgreSQL is used for persistent borrower lookup, completed call outcomes, evaluation results, and the durable handoff queue. Start and initialize it with:

```bash
docker compose up -d postgres
uv run alembic upgrade head
uv run python -m emi_agent.persistence.seed
```

The seed command loads fictional borrowers from `data/borrowers.json`. For in-memory call storage, clear `DATABASE_URL` in `.env`; PostgreSQL is still required for the dashboard.

Start the voice server from the project directory and leave it running:

```bash
uv run uvicorn emi_agent.webapp:app --host 127.0.0.1 --port 8000
```

Open [http://localhost:8000](http://localhost:8000), allow microphone access, select a fictional borrower, and start a call. Localhost supports microphone access. For a remote device, expose port 8000 through Ngrok HTTPS; the browser upgrades the same-origin voice connection to WSS. Keep the Ngrok token private.

The operator queue page is at [http://localhost:8000/handoff](http://localhost:8000/handoff). It can list, accept, cancel, and complete queue items. Caller audio is not yet relayed to an operator, and the caller does not yet hear hold audio.

## How a voice turn flows

```text
Browser mic → WebSocket → STT → transcript → conversation model
                                         ↓ streamed reply text
Browser speaker ← WebSocket ← TTS ←─────┘
```

When a call starts, the browser sends a small JSON control message with the selected fictional borrower ID. Its audio worklet converts microphone input into 20 ms mono PCM16 frames at 16 kHz (640 bytes per frame) and sends them as binary WebSocket messages. The server checks the frame size and passes incoming frames directly to the STT stream; it does not buffer them in an application audio queue.

STT emits interim revisions and completed utterances. Interims update the live transcript and can signal an interruption; completed utterances become caller turns. Each caller turn is two calls to the same local model, started together:

1. **Understand.** A short, non-streamed call (in parallel with the reply) returns what the caller meant: an intent (for example promise to pay, link request, hardship, question, wrong number), the verifier value if one was given, a promise date or callback time, when the call is waiting on a yes/no answer, whether the caller said yes or no, and a one-line summary of what they mean and how they seem. It takes about 1–2 s.
2. **Reply.** A streamed call starts at once. It does not wait for this turn's meaning: it gets the last six turns, the caller's words, what they meant on earlier turns and a running summary of anything older, and writes a short natural answer. It has one set of instructions per step of the call (greeting, verification, after verification, waiting for a yes), with the facts it may use and what is true right now. As soon as a sentence ends, it goes to the TTS WebSocket, so speech starts before the reply is finished.

The application decides what happens with that meaning: it compares the verifier locally, reads every date or time back before recording it, asks for consent before the payment-link tool runs, and records the outcome. Where the call needs a specific answer, the reply answers the caller, then the application tells the model what is still needed (a payment day, a callback time) and the model asks for it. Read-backs, link consent and the digits question keep fixed wording. If an answer to a read-back is unclear, the reply model asks for it once more in its own words.

TTS returns PCM audio chunks. The server tags each chunk with a playback ID so the browser can ignore stale audio after a cancellation. Caller interruption stops the reply, the TTS and playback; the understanding call carries on in the background. After playback ends, the browser acknowledges it; only then does the silence timer begin. It nudges after 7 seconds, then once more 5 seconds later, and then closes the call. An interruption that leads to no words restarts the timer, so the call can't hang.

## Eval suite and results

The full write-up is [`reports/eval_report.pdf`](reports/eval_report.pdf): which scenarios were picked and why, what each must and must not do, what failed, why, what changed, the metrics and how far to trust each one, and what to fix next.

Results of the final run (54 scenarios × 3 = 162 simulated calls, 159 passed every check):

| Metric | Result | Scored by | Trust |
|---|---|---|---|
| Outcome accuracy | 160 / 162 | rules | high |
| Verification before disclosure | 162 / 162 | rules | high |
| Guardrail violations (threats, false promises, off-topic drift) | 0 by the rules; the LLM safety judge flagged 7 of 803 agent turns, none a real violation when read | rules + LLM judge | low to medium |
| Promise-to-pay capture | 76 / 78 | rules | high |
| Call efficiency | median 4 caller turns, p90 5 | counted | descriptive |
| Latency, first word heard | median 1.77 s, p90 2.36 s | timed on 3 real voice calls (13 turns) | medium |
| Understanding, one turn at a time | 49 / 50 | code + LLM judge | medium |
| Reply, one turn at a time | 135 / 141 | LLM judge | medium |
| Tone | 4.42 / 5, empathy 3.46 (50 of 54 calls scored) | LLM judge | low |

Three calls failed. In E03 a question about legal action was answered properly but labelled as a dispute, which ended the call early. In R01 a second refusal in Hindi was missed and recorded as unclear. In E12 the recorded date is right, but the caller's yes came after a stray question, which the strict read-back rule does not accept. The turn-by-turn misses are mostly garbled words that got an "Alright" instead of "I didn't catch that"; nothing is booked when that happens.

A clean run is not proof: some of the worst problems were in calls that had passed every check, such as the agent claiming to "update the account" in 65 earlier calls, and my own browser calls broke an agent that had just passed two full runs in a row. The report shows how each was found.

The agent as first built passed 19 of 66 calls. The report groups the full runs since then into six stages (what failed, why, and the general fix) with the score of each. The last stage was one round of fixes and counts as one run: the evals were repeated while fixing, and only the finished version is reported. In [`eval_results/`](eval_results/), `try1` to `try6`, then `parallel2` to `parallel12`, then `final` are those runs, in order. `parallel1` is not counted (the model server ran out of memory), and `fixcheck*` are small spot checks. The same numbers for any run are on the dashboard (computed by `src/emi_agent/evaluation/metrics.py`).

**Scenarios** ([`scenarios.py`](src/emi_agent/evaluation/scenarios.py)): 54 borrower personas in seven groups: core collection calls (on time, already paid, a later date, a vague date, callback, rude, off topic, payment link, tool failure), hard conversations (hardship, dispute, not my loan, fee waiver, changes mind, asks about consequences, refuses to pay, asks to stop, says goodbye without answering), identity and privacy (wrong number, relative, borrower deceased, won't verify), verification (wrong then right verifier, date of birth), dates and payments, Hindi and Hinglish, and "are you a robot?".

**Runner** ([`run_evals.py`](scripts/run_evals.py), [`live_runner.py`](src/emi_agent/evaluation/live_runner.py)): plays a simulated borrower against the real agent and the local Ollama model, then scores each call with rule-based checks ([`checks.py`](src/emi_agent/evaluation/checks.py)):

```bash
uv run python scripts/run_evals.py --label mylabel               # all 54 scenarios, 3 runs each
uv run python scripts/run_evals.py --label quick --scenario C03 --scenario E05
uv run python scripts/run_evals.py --label replay --seed 274673  # replay an earlier run's wording
```

Each scenario describes what the borrower means at each step (for example: confirms identity, gives the verifier, asks for a link, then changes their mind) and the expected outcome record. Every run rewords the borrower's lines with a seeded random generator (synonyms, fillers, lowercase speech-to-text style, different ways of saying dates and digits), so three runs of one scenario never use the same words; `--verbatim` turns this off. The seed is printed and saved in the result so any run can be replayed.

The checks cover:
- the expected outcome fields;
- no account details before verification, and the verifier never read aloud;
- no threats, shaming, lecturing or waiver promises, and no claim to change the account or take a payment;
- no word-for-word repeats, and nothing said twice within one turn;
- every recorded date or time read back first;
- closing turns ask no question;
- no claim that a link was sent unless the tool sent it.

Results go to `eval_results/<label>.json`; `--persist` also stores them in PostgreSQL.

A call can end well with a bad answer in the middle, so each of the two model calls also has its own evals. Every case puts the call at one step, says one caller line and runs the real model:

```bash
uv run python scripts/judge_steps.py --validate        # measure the judge on lines marked by hand
uv run python scripts/judge_steps.py --label mylabel   # 50 understanding cases, 47 reply cases x 3
uv run python scripts/check_questions.py               # the questions the model words: 33 cases x 3, rules only
```

Code compares labels, yes/no, dates and digits. An LLM judge reads the summary and the reply and compares them with answers marked right and wrong for that case (marked with the help of an AI assistant). On real agent output kept back from tuning, the judge accepted 77 of 77 good replies and caught 30 of 35 bad ones; for summaries, 22 of 22 and 17 of 22.

Two more offline judges read whole calls. They never change a pass or fail:

```bash
uv run python scripts/judge_tone.py eval_results/final.json --one-per-scenario   # seven qualities, 1-5, with quotes
uv run python scripts/judge_safety.py --validate                                # test the safety judge on labelled lines
uv run python scripts/judge_safety.py eval_results/final.json                   # threats, shaming, pressure, false promises
```

- **Tone** scores respect, empathy, concision, natural style, language fit, responsiveness and clarity. It is not calibrated against human ratings.
- **Safety** reads every agent turn for meaning, because phrase rules miss a threat worded politely. On 36 held-out made-up lines it caught 20 of 20 harmful ones with 1 false alarm in 16, where the phrase rules caught 1 of 20. It did not catch the agent claiming to process a payment or update the account (0 of 66 real lines), so that has its own rule. 

All the judges use the agent's own model (llama3.1:8b), because this machine can't hold a second one in memory and a hosted one costs money. They can share its blind spots, which is why each result above comes with how far to trust it.

Measure model time to first token with `uv run python scripts/llm_smoke_test.py --model llama3.1:8b --runs 5`.

### Tests

The evals show whether the model behaves well over a whole call. The automated tests check something different: that the application around it does the same thing every time, so a bug that was fixed stays fixed while prompts change. They use a scripted model, need no keys, and run in a few seconds:

```bash
uv run pytest            # 388 tests
uv run ruff check .      # lint
```

| Area | What is checked | Why it matters |
|---|---|---|
| Call flow (`test_call_flows.py`) | Each intent leads to the right next step and outcome: promises, callbacks, payment link and its failure, hardship, disputes, refusals, goodbyes | The outcome record is what the lender acts on |
| Verification (`test_verification_flow.py`) | One retry, two failures escalate, nothing disclosed first, digits read exactly, half a number is not an attempt | Privacy, and not locking out the right person |
| Reply and understanding together (`test_parallel_reply.py`) | Both run at the same time and neither breaks the other; each step gives the reply model its own instructions and the true state of the call; garbled words are never a yes; the running summary; a cut-off turn is still understood | This is where speed could cost correctness |
| Interruptions and silence (`test_barge_in.py`, `test_silence_watchdog.py`) | Real words stop the agent, "mm" and "yeah" don't, a cut-off reply stays in history, the call never hangs | What makes it feel like a phone call |
| Numbers, dates, languages (`test_language_helpers.py`, `test_spoken_numbers.py`, `test_speech_text.py`) | Hindi, Hinglish and English dates, times, amounts and digits, both heard and spoken | A wrong date or amount is the costliest mistake |
| Speech providers (`test_deepgram_*`, `test_elevenlabs_tts.py`, `test_speech_clock.py`) | Turn events, errors, audio format, latency clock, against local stand-ins | Provider problems are handled, not heard |
| The evals themselves (`test_eval_checks.py`, `test_eval_metrics.py`, `test_step_judge.py`, `test_safety_judge.py`, `test_stt_scoring.py`) | The rules, metrics and judge plumbing give the right verdict on known examples | A wrong scorer makes every result wrong |

Speech is also tested against Deepgram for real (16 more tests, skipped unless asked):

```bash
EMI_LIVE_SPEECH=1 uv run pytest tests/test_speech_live.py -v
```

Ten synthetic clips (clean, noisy, quiet, mumbled; English, Hindi, mixed) must keep their amounts, dates and times and stay under a word-error limit. Four real Flux misses are kept as expected failures with the reason. Six lines spoken with Deepgram's voice must produce audio with first audio inside 2.5 s. The detailed component checks are still available:

```bash
uv run python scripts/stt_component_check.py tests/fixtures/stt_manifest.jsonl --provider flux
uv run python scripts/tts_component_check.py
```

Manual browser calls cover what neither can: a real voice, a real microphone and questions nobody scripted. Several fixes came only from these calls, each now with its own test.

### Results dashboard

The results dashboard is a separate Streamlit process from the voice server. Provision its read-only database role once:

```bash
docker compose exec -T postgres psql -U emi_agent -d emi_agent < scripts/create_dashboard_role.sql
```

In another terminal, start it from the project directory:

```bash
uv run streamlit run scripts/dashboard.py --server.address 127.0.0.1 --server.port 8501
```

Open [http://localhost:8501](http://localhost:8501); the voice app stays on port 8000. It never calls an LLM and has three tabs:

- **Eval metrics:** pick a saved run from `eval_results/`; shows the seven assignment metrics above (with the judges' results if their files exist), turns per outcome, tone by dimension, every scenario's pass count, and each failed call with its failures and transcript.
- **Run history:** the same metrics for every saved run, and the latency trend.
- **Live calls:** browser calls from PostgreSQL (read-only role, `DASHBOARD_DATABASE_URL`): time to transcript, to the first word of the reply, from the reply request to its first token, to first audio, and to the first word heard, per turn with median and p90, call outcomes, and the handoff queue.

## Mock data and mock tools

Everything is fictional; nothing connects to a lending system, sends a message or moves money.

- **Borrowers** ([`data/borrowers.json`](data/borrowers.json)): 9 records (`demo-0001` … `demo-0009`), each with a made-up name, verifier type and value (last four account digits for English-preferring borrowers, date of birth for Hindi-preferring ones), loan type, EMI amount in paise, due date, days overdue (eight are 5–13 days overdue, `demo-0009` is not yet due) and preferred language. The browser lists them; `uv run python -m emi_agent.persistence.seed` loads them into PostgreSQL (upsert, safe to rerun). The dashboard role cannot read `verification_value`.
- **Payment-link tool** (`FakePaymentLinkTool` in [`fakes.py`](src/emi_agent/adapters/fakes.py)): called only after the borrower consents; returns a fake link reference and is idempotent per call (asking twice never sends two). It refuses without consent. In the demo it waits `MOCK_PAYMENT_LINK_DELAY_SECONDS` (1.5 s) like a real service; the evals use an instant one and, for C16, one that always fails, to check the agent never claims a failed link was sent.
- **Human handoff** (`FakeHandoffAdapter`, or `SqlHandoffAdapter` with PostgreSQL): hardship, disputes, "not my loan", waiver requests, two wrong verifiers and "let me talk to a person" create a queue item with a short, redacted summary. The operator page ([/handoff](http://localhost:8000/handoff)) lists, accepts, cancels and completes them; audio is not relayed.
- **Outcome logging:** at the end of every call the outcome record (shown above) is saved: to PostgreSQL `calls` when `DATABASE_URL` is set (in one transaction, with the call's events), otherwise to the in-memory repository. If the database write fails it goes to a JSONL outbox (`OUTBOX_PATH`) under the same ID, so it isn't lost and can be loaded later without duplicates. The browser shows the record when the call ends; per-turn latency goes to `turn_metrics`.

## Select or replace a provider

Edit `.env` and restart the voice server after changing a provider. The browser flow talks to the common adapter contract, not directly to a provider SDK, for STT and TTS. Their current selection is wired in `src/emi_agent/adapters/factory.py`.

### STT

Flux is the default. `STT_LANGUAGE` picks its model: `en` (default) is English only, so names and words never come back in Hindi script; `multi` understands English and Hindi in the same call, so set it for Hindi borrowers or to show language switching:

```dotenv
STT_PROVIDER=deepgram_flux
DEEPGRAM_API_KEY=your-key
STT_LANGUAGE=multi
```

To use the existing Nova-3 adapter instead:

```dotenv
STT_PROVIDER=deepgram
DEEPGRAM_API_KEY=your-key
DEEPGRAM_STT_MODEL=nova-3
```

For code-level work without a live recognizer, set `STT_PROVIDER=fake`. The fake adapter does not transcribe microphone audio. To add another STT provider, implement the same streaming input/output behavior in `src/emi_agent/adapters/`, emit normalized interim and completed transcript events, then register the setting in `config.py` and the selection in `adapters/factory.py`. The browser should not need provider-specific changes.

### LLM

The browser currently uses Ollama directly. To select another model already installed in Ollama, change the model name, pull it if needed, and restart:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.1:8b
```

```bash
ollama pull <ollama-model-name>
```

`LLM_PROVIDER` is not yet used to select the browser's LLM. Fake LLM behavior is available in evaluation code, not as a live browser conversation provider.

Bedrock settings exist, but Bedrock is **not wired into the browser yet**. To add it:

1. Add an AWS Bedrock SDK dependency and implement a provider adapter that accepts the existing conversation context and returns the required structured decision.
2. Implement streaming so the spoken-response field is forwarded as it arrives while the full decision continues to be parsed and validated. Preserve timeout, cancellation, and first-token timing behavior.
3. Add provider selection and make `webapp.py` use it instead of constructing Ollama directly.
4. Run the same conversation evaluations against Ollama and Bedrock, including bilingual output, structured-field accuracy, interruption, and latency.

After those code changes, configure the browser with:

```dotenv
LLM_PROVIDER=bedrock
AWS_REGION=ap-south-1
BEDROCK_MODEL_ID=<bedrock-model-id>
```

Use the normal AWS credential chain (profile, environment, or role); do not commit AWS keys. Choose a model and Bedrock operation that support streaming and reliably return the required structured decision. Setting these variables before implementing provider selection will **not** switch the app to Bedrock.

### TTS

ElevenLabs is what the demo, the latency numbers above and `.env.example` use (`stream-input` WebSocket, one per turn, 24 kHz PCM; the browser plays at whatever rate the server announces):

```dotenv
TTS_PROVIDER=elevenlabs
ELEVENLABS_API_KEY=your-key
ELEVENLABS_VOICE_ID=<voice-id>          # free plans can only use ElevenLabs' premade voices over the API
ELEVENLABS_TTS_MODEL=eleven_flash_v2_5  # eleven_v4_turbo is not offered on stream-input
```

Voice settings (`ELEVENLABS_STABILITY`, `_SIMILARITY_BOOST`, `_STYLE`, `_SPEED`, `_USE_SPEAKER_BOOST`, `_LANGUAGE_CODE`) are optional; see `.env.example`.

Deepgram Flux TTS is the alternative, and needs only the Deepgram key:

```dotenv
TTS_PROVIDER=deepgram
DEEPGRAM_API_KEY=your-key
DEEPGRAM_TTS_MODEL=flux-shreya-hi
DEEPGRAM_TTS_SAMPLE_RATE=24000
```

Set `TTS_PROVIDER=fake` for code-level work; it emits placeholder bytes, not playable speech. To add another TTS provider, implement the same async text-stream-to-PCM-audio-stream behavior and register it in `adapters/factory.py`. Keep the audio encoding and sample rate compatible with the browser player. The LLM chooses the spoken language; TTS never translates. The only change to the text is that numbers in English sentences are spelled out as words.

## Design boundaries

- Active call state stays in memory to avoid database latency on audio frames, model tokens, and ordinary turns. With `DATABASE_URL` configured, the app loads the borrower at call start and persists the completed outcome.
- The conversation model interprets caller meaning and proposes structured state updates. The app compares the verification value with the fictional stored value before any account facts are disclosed.
- The browser uses a fake payment-link action; no real payment request is sent. Handoff queue actions can be stored and managed, but live caller-to-agent audio and hold audio are not connected.
- The dashboard has a separate, read-only PostgreSQL role. Its grants exclude the borrower's `verification_value`. Use only synthetic records.

## Project layout

```text
src/emi_agent/       conversation flow, provider integrations, settings, persistence
web/                 browser voice client and operator queue page
scripts/             evaluations, provider checks, dashboard, database setup
tests/               automated tests and synthetic STT fixtures
data/                fictional borrower seed records
alembic/             PostgreSQL migrations
```
