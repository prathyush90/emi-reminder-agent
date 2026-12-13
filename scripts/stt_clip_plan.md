# Synthetic STT clip plan

Use these lines to record or generate synthetic clips. Speak each line once, naturally, without reading the punctuation aloud. Do not include real borrower information. If using audio downloaded from Deepgram, use the actual transcript of that clip as `reference`; these lines are only references for clips made from these scripts.

The evaluator expects WAV, PCM16, mono, 16 kHz audio. Keep one utterance per clip. For a condition such as noise or low volume, make a separate recording of the same line and name the condition accurately. Do not simulate overlap by mixing another intelligible utterance into a clip; add that as a separate stress clip only if you can transcribe the target speaker reliably.

| Clip filename | Language | Condition | Exact spoken reference | Critical slots |
| --- | --- | --- | --- | --- |
| `en_clean_amount.wav` | `en-IN` | `clean` | I can pay fifteen thousand rupees on the twenty fifth of December. | amount: `fifteen thousand rupees`; date: `twenty fifth of December` |
| `en_clean_name.wav` | `en-IN` | `clean` | My name is Kavya Menon, and I will make the payment tomorrow. | name: `Kavya Menon`; date: `tomorrow` |
| `en_number_noise.wav` | `en-IN` | `background_noise` | I said fifty thousand, not fifteen thousand rupees. | amount: `fifty thousand` |
| `en_mumble.wav` | `en-IN` | `mumbled` | I need a little more time to arrange the payment. | intent: `more time` |
| `en_low_volume.wav` | `en-IN` | `low_volume` | Please call me back after six in the evening. | callback time: `six in the evening` |
| `hi_clean_amount.wav` | `hi-IN` | `clean` | मैं पंद्रह हज़ार रुपये पच्चीस दिसंबर को दे दूँगा। | amount: `पंद्रह हज़ार रुपये`; date: `पच्चीस दिसंबर` |
| `hi_clean_callback.wav` | `hi-IN` | `clean` | कृपया मुझे कल सुबह दस बजे वापस फोन कीजिए। | date: `कल`; callback time: `दस बजे` |
| `hi_noise_name.wav` | `hi-IN` | `background_noise` | मेरा नाम काव्या मेनन है, और मुझे थोड़ा और समय चाहिए। | name: `काव्या मेनन`; intent: `थोड़ा और समय` |
| `mix_clean_amount.wav` | `en-IN` | `code_mixed` | मैं fifty thousand rupees पच्चीस दिसंबर को pay करूँगा। | amount: `fifty thousand rupees`; date: `पच्चीस दिसंबर` |
| `mix_clean_callback.wav` | `hi-IN` | `code_mixed` | Please mujhe कल शाम छह बजे call करना। | callback time: `छह बजे`; date: `कल` |
| `en_date_clean.wav` | `en-IN` | `clean` | I can pay five thousand rupees on the first of January. | amount: `five thousand rupees`; date: `first of January` |
| `hi_mumbled.wav` | `hi-IN` | `mumbled` | मुझे भुगतान करने के लिए थोड़ा और समय चाहिए। | intent: `थोड़ा और समय` |

Record at least these 12 clean/conditioned clips. For robust condition comparisons, make a second clean copy of each noisy, mumbled, or low-volume line and preserve both files. Use the exact words actually spoken as the manifest reference; spontaneous deviations must be transcribed verbatim. A critical slot should be a short exact phrase that must survive recognition, not a paraphrase.

## Manifest format

Create `yal_emi_voice_agent/tests/fixtures/stt_manifest.jsonl` with one JSON object per audio clip. Paths are relative to the manifest file. Example:

```json
{"clip":"audio/en_clean_amount.wav","reference":"I can pay fifteen thousand rupees on the twenty fifth of December.","language":"en-IN","condition":"clean","critical_slots":{"amount":"fifteen thousand rupees","date":"twenty fifth of December"}}
```

Use the canonical clip filename as the case ID (or add a unique `case_id` field). Store only synthetic audio. The script writes its aggregate report to the parent workspace at `artifacts/stt_component_check.json`.
