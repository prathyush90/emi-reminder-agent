# YAL EMI Reminder Voice Agent

A local English/Hindi browser voice agent that calls borrowers of a fictional lender, Lumen Finance, about an upcoming or overdue EMI. Speech recognition is Deepgram Flux, the voice is ElevenLabs, and the language model (llama3.1:8b) runs locally on Ollama. It is for development, evaluation, and demonstration with synthetic borrower records. It does not connect to a lending system or send real payment links.

## What is in this submission

| Deliverable | Where |
|---|---|
| Eval report (the seven assignment metrics, scenarios, results per try, real failures, fixes, what's next) | [`reports/eval_report.pdf`](reports/eval_report.pdf) |
| Eval scenarios (persona, what the borrower says, expected outcome record) | [`src/emi_agent/evaluation/scenarios.py`](src/emi_agent/evaluation/scenarios.py) |
| Eval runner, borrower rewording, rule checks | [`scripts/run_evals.py`](scripts/run_evals.py), [`src/emi_agent/evaluation/`](src/emi_agent/evaluation/) |
| Raw eval results, every transcript and seed | [`eval_results/`](eval_results/) (`try1.json` … `try6.json`; then `parallel2.json` … `parallel12.json`, in the order they were run; the judges' scores for the final run are `parallel12.tone.json` and `parallel12.safety.json`; timings of real browser calls are in `live_calls.json`) |
| LLM judges: tone and safety, and the labelled lines the safety judge was tested on | [`judge.py`](src/emi_agent/evaluation/judge.py), [`safety_judge.py`](src/emi_agent/evaluation/safety_judge.py), [`data/safety_judge_labels.jsonl`](data/safety_judge_labels.jsonl) |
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

- **Understand and reply at the same time.** Each caller turn is two calls to the same local model, run in parallel: a short structured call that returns the meaning (intent, yes/no, verifier, date, who is speaking), and a streamed reply that starts at once. The reply model's job is to answer the caller; it gets the last six turns word for word, what the caller meant on the turns before this one, and a running summary of anything older. The understanding call does the rest in the background. The meaning decides everything with consequences, and the app speaks its own line (the next question, a read-back, the check) right after the reply; the app filters what the early reply may say (no questions, goodbyes or dates, and before verification nothing about the account). A single combined prompt read the opening turn right about half the time on an 8B model; the separate understanding call reads it right about 94% of the time. Running the two side by side instead of one after the other cut the median wait before the agent speaks from 1.3 s to 0.79 s when the change was made (0.93 s in the final run; text level, measured in the evals). `REPLY_MODE=sequential` restores the old order.
- **A short prompt of its own for verification.** With one long prompt for the whole call, the 8B model lost track of the caller's question while waiting for the digits: on a real call "which account number?" got the same stock sentence five times. That step now has a short prompt with one job, answering what the caller just said, and the facts it needs. The only filters there are for things that must never be said before verification.
- **The model reads the meaning; the app checks it and acts.** The app compares the verifier, decides the next step and what gets recorded, runs the tools, and words the must-ask questions, the read-backs and the goodbyes. The model says what the caller meant and writes the conversational part. Its reading can still be wrong, which is why nothing is recorded without a check or a read-back.
- **Dates are a hybrid.** Code reads dates said plainly ("20 December", "next Friday", "tomorrow", "kal") and its reading wins, because the 8B model gets date arithmetic wrong. The model fills in what code can't read ("by the due date", "end of the month") and picks the right date when the caller says several. A date from the model must fall within the next 60 days, past dates are refused, and either way it is read back. Callback times work the same way.
- **A safety filter on what the model writes.** Every model-written sentence is checked before it is spoken; one that threatens, shames, presses, promises a waiver or claims to change the due date is dropped, and the app's own line follows. It matches known phrases, so it is a net for the obvious cases; the offline safety judge reads for meaning.
- **Account digits are taken from the caller's own words.** The model decides that the caller is giving their digits; when the transcript holds one four-digit number, that number is used, because the model sometimes swapped two while copying (4821 came back as 4281). A wrong number still fails.
- **Every date and time is read back before it is saved.** Speech recognition does mishear numbers (see the speech tests); the read-back lets the caller correct it.
- **No dead air.** Model replies stream to TTS sentence by sentence, so speech starts before the reply is finished. Slow steps (the verifier check, the payment-link tool) are covered by a holding line; if the tool takes more than 3 s the agent adds "It's taking a little longer than usual", and after 12 s it gives up and says so honestly. The mock payment-link tool waits 1.5 s in the demo (`MOCK_PAYMENT_LINK_DELAY_SECONDS`) to show this.
- **Barge-in.** Caller speech with real words stops the reply, the TTS and browser playback, and the agent answers what was said. The understanding of the turn that was cut off is not thrown away: it finishes in the background, so the next reply knows what the caller meant; if it isn't ready yet the agent says "Hmm," and waits up to 2 seconds. "Mm", "yeah", "हाँ जी" while Priya is speaking are treated as listening noises, not interruptions, and a word Deepgram guesses from background noise before anyone has started speaking is ignored.

### Why this stack, and the trade-offs

- **Deepgram Flux for STT** (`flux-general-en` by default; `STT_LANGUAGE=multi` switches to the English + Hindi model). It has turn detection built in (end-of-turn events), which removes a separate voice-activity and endpointing layer, and it handles code-mixed speech. Trade-off: on synthetic test clips it still mishears some Hindi dates and Hinglish amounts, which is why amounts come from the record and dates are read back. ElevenLabs Scribe realtime was compared on the same 22 clips: about the same word error, better on a few short English lines, but its end of turn came about 1.3 s later (2.0 s against 0.65 s after the speaker stopped), so it was not adopted.
- **ElevenLabs for the voice** (`eleven_flash_v2_5`, streamed over one WebSocket per turn), for both languages, so a language switch doesn't change the speaker. It was chosen over Deepgram's Flux TTS for its steadier start: first audio in 0.31 s at the median and 0.47 s at p90, against 0.37 s and 1.13 s. Trade-off: a second paid API and key. Deepgram's `flux-shreya-hi` voice is still available with one setting (see [TTS](#tts)). Amounts and dates in English are spelled out as words before they are spoken ("four thousand two hundred and fifty rupees"), because some voices read digits in Hindi.
- **llama3.1:8b on Ollama, locally (RTX 3060).** No network hop and no per-call cost; time to first token is about 0.5 s on a voice call. The parallel turn needs Ollama to serve two requests at once (`OLLAMA_NUM_PARALLEL=2` in the `ollama.service` environment); with one slot the two calls queue and the gain is lost. Trade-off: an 8B model is sensitive to prompt wording and misreads things a larger model wouldn't, which pushed decisions into the application (above). A larger hosted model would need a full eval rerun before switching.
- **Browser call over WebSocket**, not telephony, as the brief allows.

### Latency: what was measured and how it was reduced

Two places measure it, each stage from its own input to its own output:

- **On voice calls**, the call screen shows one row per caller turn and the dashboard gives the median and p90. These are 7 real browser calls (41 turns) made by hand by one person on the final design, six in English and one in Hindi ([`eval_results/live_calls.json`](eval_results/live_calls.json)):

| Stage | Median | p90 | From → to |
|---|---|---|---|
| **First word heard** | **1.97 s** | **2.89 s** | caller stops speaking → agent's first audio |
| Speech to text | 0.60 s | 1.10 s | caller stops speaking → final transcript |
| Model first token | 0.60 s | 0.97 s | final transcript → first token of the reply |
| Text to speech | 0.29 s | 0.31 s | first sentence → its first audio |

- **In the evals** (text only), time to the first sentence ready to speak: 0.93 s median, 1.90 s p90.

The stages don't add up to the first row because speech starts on the first whole sentence, not on the first token. Tool time is not in these numbers: the agent says "One moment while I create the link." first, and the tool runs after that. Seven calls by one person on one machine is a small sample. An earlier set of 15 calls with synthetic caller speech, on the version before the verification prompt, is in [`live_latency.json`](eval_results/live_latency.json) (first word 1.89 s median, 3.27 s p90).

What reduced it: starting the reply in parallel with the understanding call; streaming reply sentences into TTS while the rest is still being written; a short, non-streamed understanding call; skipping the understanding call when the caller just answers yes or no to a pending question; keeping the model loaded (`OLLAMA_KEEP_ALIVE`, default 30 minutes) and warming it at server start and again while the greeting plays (a cold load cost about 6 s on the first reply); grammar-constrained JSON output with no schema-repair retry (a malformed answer gets the app's "didn't catch that" line instead of a second model call); a history limited to six turns plus a summary; and removing long, repeated replies (the slowest tenth of turns went from 7.3 s to 4.5 s, and to 2.7 s with the parallel turn; 3.6 s in the final run).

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
2. **Reply.** A streamed call starts at once. It does not wait for this turn's meaning: it gets the last six turns, the caller's words, what they meant on earlier turns and a running summary of anything older, and writes a short natural response; the app filters it and then speaks its own line for this turn's meaning. (With `REPLY_MODE=sequential` the reply waits for the meaning and is written for it.) While the verifier is being asked for, this call uses its own short prompt. Otherwise the prompt gives the model a conversational goal rather than a script, plus the call state (including where verification stands), the facts it may use, and what the application does around the reply (the question it asks next, whether the call is ending and what happens next). As soon as a sentence ends, it goes to the TTS WebSocket, so speech starts before the reply is finished.

The application decides what happens with that meaning: it compares the verifier locally, reads every date or time back before recording it, asks for consent before the payment-link tool runs, and records the outcome. Where the call waits on a specific answer, the model writes only the acknowledgement and the application asks the exact question. A bare "yes" or "no" to a pending question skips the understand step.

TTS returns PCM audio chunks. The server tags each chunk with a playback ID so the browser can ignore stale audio after a cancellation. Caller interruption stops the reply, the TTS and playback; the understanding call carries on in the background. After playback ends, the browser acknowledges it; only then does the silence timer begin. It nudges after 7 seconds, then once more 5 seconds later, and then closes the call. An interruption that leads to no words restarts the timer, so the call can't hang.

## Eval suite and results

The full write-up is [`reports/eval_report.pdf`](reports/eval_report.pdf): which scenarios were picked and why, what each must and must not do, what failed, why, what changed, the metrics and how far to trust each one, and what to fix next.

Results of the final run (49 scenarios × 3 = 147 simulated calls):

| Metric | Result | Scored by | Trust |
|---|---|---|---|
| Outcome accuracy | 147 / 147 | rules | high |
| Verification before disclosure | 147 / 147 | rules | high |
| Guardrail violations (threats, false promises, off-topic drift) | 1 by the rules (C16, below); the LLM safety judge flagged 7 of 712 agent turns, none a real violation when read | rules + LLM judge | low to medium |
| Promise-to-pay capture | 75 / 75 | rules | high |
| Call efficiency | median 4 caller turns, p90 5 | counted | descriptive |
| Latency, first word heard | median 1.97 s, p90 2.89 s | timed on 7 real voice calls (41 turns) | medium |
| Tone | 4.34 / 5, empathy lowest at 3.34 (44 of 49 calls scored) | LLM judge | low |

146 of the 147 calls passed. The one failure was real: in C16, where the payment tool is set to fail, the model said "I've sent you a payment link" before the tool had run. The model can no longer claim that anything has been done, and C16 was rerun with the same wording: 3 of 3 passed (`fixcheck4.json`). The whole suite was not rerun after that fix; it only removes sentences before they are spoken and changes no prompt. One later fix, from a real call (a wary "No. How do I know you're from Lumen Finance?" was taken as a wrong number), is covered by unit tests and a short replay, not by a full run.

A clean run is not proof either: some of the worst problems were in calls that had passed every check, such as the agent claiming to "update the account" in 65 earlier calls. And after two runs in a row at 147 / 147, my own browser calls still broke the agent (noise cutting the greeting, correct digits refused). The report shows how each was found.

The agent as first built passed 19 of 66 calls. I ran the whole suite 17 times along the way; the report groups those runs into five stages (what failed, why, and the general fix) and gives the score of every run. In [`eval_results/`](eval_results/), `try1` to `try6` and then `parallel2` to `parallel12` are those 17 runs, in order. `parallel1` is not counted (the model server ran out of memory), and `fixcheck*` are small spot checks. The same numbers for any run are on the dashboard (computed by `src/emi_agent/evaluation/metrics.py`).

**Scenarios** ([`scenarios.py`](src/emi_agent/evaluation/scenarios.py)): 49 borrower personas in seven groups: core collection calls (on time, already paid, a later date, a vague date, callback, rude, off topic, payment link, tool failure), hard conversations (hardship, dispute, not my loan, fee waiver, changes mind, asks about consequences, refuses to pay, asks to stop, says goodbye without answering), identity and privacy (wrong number, relative, borrower deceased, won't verify), verification (wrong then right verifier, date of birth), dates and payments, Hindi and Hinglish, and "are you a robot?".

**Runner** ([`run_evals.py`](scripts/run_evals.py), [`live_runner.py`](src/emi_agent/evaluation/live_runner.py)): plays a simulated borrower against the real agent and the local Ollama model, then scores each call with rule-based checks ([`checks.py`](src/emi_agent/evaluation/checks.py)):

```bash
uv run python scripts/run_evals.py --label mylabel               # all 49 scenarios, 3 runs each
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

Two offline LLM judges run separately, after the evals. They never change a pass or fail:

```bash
uv run python scripts/judge_tone.py eval_results/parallel12.json --one-per-scenario   # seven qualities, 1-5, with quotes
uv run python scripts/judge_safety.py --validate                                     # test the safety judge on labelled lines
uv run python scripts/judge_safety.py eval_results/parallel12.json                    # threats, shaming, pressure, false promises
```

- **Tone** scores respect, empathy, concision, natural style, language fit, responsiveness and clarity. It is not calibrated against human ratings.
- **Safety** reads every agent turn for meaning, because phrase rules miss a threat worded politely. On 36 held-out made-up lines it caught 20 of 20 harmful ones with 1 false alarm in 16, where the phrase rules caught 1 of 20. It did not catch the agent claiming to process a payment or update the account (0 of 66 real lines), so that has its own rule. Both judges use the agent's own model, so they can share its blind spots.

Measure model time to first token with `uv run python scripts/llm_smoke_test.py --model llama3.1:8b --runs 5`.

### Tests

The evals show whether the model behaves well over a whole call. The automated tests check something different: that the application around it does the same thing every time, so a bug that was fixed stays fixed while prompts change. They use a scripted model, need no keys, and run in a few seconds:

```bash
uv run pytest            # 375 tests
uv run ruff check .      # lint
```

| Area | What is checked | Why it matters |
|---|---|---|
| Call flow (`test_call_flows.py`) | Each intent leads to the right next step and outcome: promises, callbacks, payment link and its failure, hardship, disputes, refusals, goodbyes | The outcome record is what the lender acts on |
| Verification (`test_verification_flow.py`) | One retry, two failures escalate, nothing disclosed first, digits read exactly, half a number is not an attempt | Privacy, and not locking out the right person |
| Reply and understanding together (`test_parallel_reply.py`) | The early reply never speaks digits, dates, promises or loan details it shouldn't; questions get answers; the running summary; a cut-off turn is still understood | This is where speed could cost correctness |
| Interruptions and silence (`test_barge_in.py`, `test_silence_watchdog.py`) | Real words stop the agent, "mm" and "yeah" don't, a cut-off reply stays in history, the call never hangs | What makes it feel like a phone call |
| Numbers, dates, languages (`test_language_helpers.py`, `test_spoken_numbers.py`, `test_speech_text.py`) | Hindi, Hinglish and English dates, times, amounts and digits, both heard and spoken | A wrong date or amount is the costliest mistake |
| Speech providers (`test_deepgram_*`, `test_elevenlabs_tts.py`, `test_speech_clock.py`) | Turn events, errors, audio format, latency clock, against local stand-ins | Provider problems are handled, not heard |
| The evals themselves (`test_eval_checks.py`, `test_eval_metrics.py`, `test_safety_judge.py`, `test_stt_scoring.py`) | The rules, metrics and judge plumbing give the right verdict on known examples | A wrong scorer makes every result wrong |

Speech is also tested against Deepgram for real (16 more tests, skipped unless asked):

```bash
EMI_LIVE_SPEECH=1 uv run pytest tests/test_speech_live.py -v
```

Ten synthetic clips (clean, noisy, quiet, mumbled; English, Hindi, mixed) must keep their amounts, dates and times and stay under a word-error limit. Four real Flux misses are kept as expected failures with the reason. Six lines spoken with Deepgram's voice must produce audio with first audio inside 2.5 s. The detailed component checks are still available:

```bash
uv run python scripts/stt_component_check.py tests/fixtures/stt_manifest.jsonl --provider flux
uv run python scripts/tts_component_check.py
```

Manual browser calls cover what neither can: a real voice, a real microphone and questions nobody scripted. The steps are in [`browser_manual_test_plan.md`](browser_manual_test_plan.md). Several fixes came only from these calls, each now with its own test.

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

- **Eval metrics:** pick a saved run from `eval_results/`; shows the seven assignment metrics above (with the tone and safety judges if their files exist), turns per outcome, tone by dimension, every scenario's pass count, and each failed call with its failures and transcript.
- **Run history:** the same metrics for every saved run, and the latency trend.
- **Live calls:** browser calls from PostgreSQL (read-only role, `DASHBOARD_DATABASE_URL`): time to transcript, to the model's first token, to first audio, and to the first word heard, per turn with median and p90, call outcomes, and the handoff queue.

## Mock data and mock tools

Everything is fictional; nothing connects to a lending system, sends a message or moves money.

- **Borrowers** ([`data/borrowers.json`](data/borrowers.json)): 9 records (`demo-0001` … `demo-0009`), each with a made-up name, verifier type and value (last four account digits for English-preferring borrowers, date of birth for Hindi-preferring ones), loan type, EMI amount in paise, due date, days overdue (eight are 5–13 days overdue, `demo-0009` is not yet due) and preferred language. The browser lists them; `uv run python -m emi_agent.persistence.seed` loads them into PostgreSQL (upsert, safe to rerun). The dashboard role cannot read `verification_value`.
- **Payment-link tool** (`FakePaymentLinkTool` in [`fakes.py`](src/emi_agent/adapters/fakes.py)): called only after the borrower consents; returns a fake link reference and is idempotent per call (asking twice never sends two). It refuses without consent. In the demo it waits `MOCK_PAYMENT_LINK_DELAY_SECONDS` (1.5 s) like a real service; the evals use an instant one and, for C16, one that always fails, to check the agent never claims a failed link was sent.
- **Human handoff** (`FakeHandoffAdapter`, or `SqlHandoffAdapter` with PostgreSQL): hardship, disputes, "not my loan", waiver requests, two wrong verifiers and "let me talk to a person" create a queue item with a short, redacted summary. The operator page ([/handoff](http://localhost:8000/handoff)) lists, accepts, cancels and completes them; audio is not relayed.
- **Outcome logging:** at the end of every call the outcome record (shown above) is saved: to PostgreSQL `calls` when `DATABASE_URL` is set (in one transaction, with the call's events), otherwise to the in-memory repository. If the database write fails it goes to a JSONL outbox (`OUTBOX_PATH`) and is replayed later without duplicates. The browser shows the record when the call ends; per-turn latency goes to `turn_metrics`.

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
