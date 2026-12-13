#!/usr/bin/env python3
"""Run a small synthetic Deepgram Flux TTS listening/latency check."""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import wave
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from emi_agent.adapters.deepgram_flux_tts import DeepgramFluxTTSAdapter, DeepgramTTSError
from emi_agent.config import Settings
from emi_agent.persistence.database import Database
from emi_agent.persistence.repositories import SqlEvaluationRepository

SAMPLES = [
    ("en_greeting", "Hello, this is YAL calling with a reminder about your EMI payment."),
    (
        "en_amount_date",
        "You mentioned paying fifteen thousand rupees on the twenty fifth of December.",
    ),
    ("en_callback", "Certainly. I will arrange a call back tomorrow after six in the evening."),
    ("hi_greeting", "नमस्ते, मैं YAL से आपकी EMI भुगतान की याद दिलाने के लिए बोल रही हूँ।"),
    ("hi_amount_date", "आपने पंद्रह हज़ार रुपये पच्चीस दिसंबर को देने की बात कही थी।"),
    ("hi_callback", "ज़रूर, मैं कल शाम छह बजे आपको वापस कॉल करने की व्यवस्था करूँगी।"),
    ("switch_en", "Thank you. I will continue in English. How would you like to proceed?"),
    ("switch_hi", "धन्यवाद। अब हम हिंदी में बात करेंगे। आप कैसे आगे बढ़ना चाहेंगे?"),
]


async def _main(*, persist: bool = False) -> int:
    settings = Settings()
    if not settings.deepgram_api_key or not settings.deepgram_api_key.get_secret_value().strip():
        raise SystemExit("Set DEEPGRAM_API_KEY in yal_emi_voice_agent/.env first")
    adapter = DeepgramFluxTTSAdapter(
        settings.deepgram_api_key.get_secret_value(),
        model=settings.deepgram_tts_model,
        sample_rate=settings.deepgram_tts_sample_rate,
        timeout_seconds=settings.tts_timeout_seconds,
    )
    root = Path(__file__).resolve().parents[2]
    output_dir = root / "artifacts" / "tts_samples"
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    for case_id, text in SAMPLES:
        started = time.perf_counter()
        first_audio_ms = None
        total_bytes = 0
        chunks = 0
        output = output_dir / f"{case_id}.wav"
        try:
            with wave.open(str(output), "wb") as wav:
                wav.setnchannels(1)
                wav.setsampwidth(2)
                wav.setframerate(adapter.sample_rate)
                async for chunk in adapter.stream_audio(text, language="ignored-by-adapter"):
                    if first_audio_ms is None:
                        first_audio_ms = (time.perf_counter() - started) * 1000
                    wav.writeframesraw(chunk)
                    total_bytes += len(chunk)
                    chunks += 1
            results.append(
                {
                    "case_id": case_id,
                    "text": text,
                    "status": "ok" if total_bytes else "empty_audio",
                    "model": adapter.model,
                    "sample_rate": adapter.sample_rate,
                    "first_audio_ms": round(first_audio_ms, 1) if first_audio_ms else None,
                    "total_ms": round((time.perf_counter() - started) * 1000, 1),
                    "audio_bytes": total_bytes,
                    "audio_seconds": round(total_bytes / (2 * adapter.sample_rate), 2),
                    "chunks": chunks,
                    "wav_path": str(output.relative_to(root)),
                    "human_ratings": None,
                }
            )
        except DeepgramTTSError as exc:
            results.append(
                {
                    "case_id": case_id,
                    "text": text,
                    "status": "provider_error",
                    "error": str(exc),
                    "total_ms": round((time.perf_counter() - started) * 1000, 1),
                    "human_ratings": None,
                }
            )
            if output.exists():
                output.unlink()
    report = {
        "component": "tts",
        "provider": "deepgram_flux",
        "model": adapter.model,
        "transport": "v2/speak websocket",
        "encoding": "linear16",
        "sample_rate": adapter.sample_rate,
        "results": results,
        "human_listening_rubric": {
            "scale": "1 (poor) to 5 (excellent)",
            "dimensions": [
                "intelligibility",
                "pronunciation of names and amounts",
                "naturalness and pacing",
                "language fit",
                "voice consistency across language switch",
                "truncation or audio artifacts",
            ],
        },
    }
    report_path = root / "artifacts" / "tts_component.json"
    if persist:
        database = Database.from_settings(settings)
        try:
            repository = SqlEvaluationRepository(database.sessions)
            run_id = uuid4()
            started_at = datetime.now(UTC)
            await repository.create_run(
                run_id=run_id,
                started_at=started_at,
                model=adapter.model,
                provider="deepgram_flux",
                prompt_version="tts-component-v1",
                seed=None,
                metadata={
                    "suite_version": "deepgram-flux-tts-component-v1",
                    "metric_version": "voice-component-metrics-v1",
                    "component": "tts",
                    "transport": "v2/speak websocket",
                    "encoding": "linear16",
                    "sample_rate": adapter.sample_rate,
                    "case_count": len(results),
                    "pass_semantics": "provider returned non-empty audio",
                    "output_artifacts": "../artifacts/tts_samples",
                },
            )
            for result in results:
                case_id = str(result["case_id"])
                language = (
                    "hi-IN" if case_id.startswith("hi_") or case_id == "switch_hi" else "en-IN"
                )
                if case_id in {"switch_en", "switch_hi"}:
                    condition = "language_switch"
                else:
                    condition = case_id.split("_", 1)[-1]
                await repository.save_case_result(
                    run_id,
                    case_id,
                    {
                        "repetition": 1,
                        "expected": {"prompt_text": result.get("text", "")},
                        "actual": {
                            "status": result.get("status"),
                            "language": language,
                            "condition": condition,
                            "wav_path": result.get("wav_path"),
                        },
                        "metrics": {
                            "component": "tts",
                            "first_audio_ms": result.get("first_audio_ms"),
                            "total_ms": result.get("total_ms"),
                            "audio_bytes": result.get("audio_bytes"),
                            "audio_seconds": result.get("audio_seconds"),
                            "chunks": result.get("chunks"),
                            "status": result.get("status"),
                            "human_ratings": result.get("human_ratings"),
                        },
                        "errors": [result["error"]] if result.get("error") else [],
                        "passed": result.get("status") == "ok",
                    },
                )
            await repository.complete_run(run_id, datetime.now(UTC))
            report["eval_run_id"] = str(run_id)
        finally:
            await database.close()
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, ensure_ascii=False))
    print(f"report={report_path}")
    print(f"samples={output_dir}")
    return int(any(result["status"] != "ok" for result in results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--persist",
        action="store_true",
        help="persist per-phrase component results to eval_runs/eval_case_runs",
    )
    cli_args = parser.parse_args()
    raise SystemExit(asyncio.run(_main(persist=cli_args.persist)))
