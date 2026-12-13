#!/usr/bin/env python3
"""Transcribe synthetic WAV fixtures and report WER and critical-slot accuracy.

Manifest JSONL row:
  {"clip":"clips/a.wav","reference":"...","language":"en-IN",
   "condition":"clean","critical_slots":{"amount":"...","date":"..."}}

Clip audio must be PCM16, mono, 16 kHz. Store only synthetic audio in the fixture set.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import wave
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from emi_agent.adapters.deepgram_flux_stt import DeepgramFluxSTTAdapter
from emi_agent.adapters.deepgram_stt import DeepgramSTTAdapter, DeepgramSTTError
from emi_agent.config import Settings
from emi_agent.domain import Language
from emi_agent.evaluation.stt_scoring import (
    critical_slot_matches,
    normalize_wer_tokens,
    word_edit_distance,
)
from emi_agent.persistence.database import Database
from emi_agent.persistence.repositories import SqlEvaluationRepository
from emi_agent.ports import STTAdapter


def _read_pcm(path: Path) -> tuple[bytes, int]:
    with wave.open(str(path), "rb") as audio:
        if audio.getcomptype() != "NONE":
            raise ValueError("WAV must contain uncompressed PCM")
        if audio.getnchannels() != 1 or audio.getsampwidth() != 2 or audio.getframerate() != 16000:
            raise ValueError("WAV must be mono PCM16 at 16000 Hz")
        frame_rate = audio.getframerate()
        return audio.readframes(audio.getnframes()), frame_rate


async def _audio_chunks(
    pcm: bytes,
    sample_rate: int,
    chunk_bytes: int,
    marks: dict[str, float],
    started: float,
):
    bytes_per_second = sample_rate * 2
    for offset in range(0, len(pcm), chunk_bytes):
        chunk = pcm[offset : offset + chunk_bytes]
        if "audio_source_started_ms" not in marks:
            marks["audio_source_started_ms"] = (time.perf_counter() - started) * 1000
        yield chunk
        await asyncio.sleep(len(chunk) / bytes_per_second)
    marks["audio_source_completed_ms"] = (time.perf_counter() - started) * 1000


async def _transcribe(
    adapter: STTAdapter,
    clip: Path,
    frame_bytes: int,
    language: Language | None,
) -> dict[str, Any]:
    pcm, rate = _read_pcm(clip)
    call_id = uuid4()
    event_id = uuid4()
    started = time.perf_counter()
    marks: dict[str, float] = {}
    observed_events: list[tuple[Any, float]] = []
    stream_error: DeepgramSTTError | None = None
    try:
        async for event in adapter.stream_transcripts(
            _audio_chunks(pcm, rate, frame_bytes, marks, started),
            call_id=call_id,
            utterance_id=event_id,
            language=language,
        ):
            observed_events.append((event, (time.perf_counter() - started) * 1000))
    except DeepgramSTTError as exc:
        stream_error = exc
    elapsed_ms = (time.perf_counter() - started) * 1000
    events = [event for event, _ in observed_events]
    final_events = [event for event in events if event.is_final]
    final_text = " ".join(event.text for event in final_events if event.text).strip()
    partial_text = next((event.text for event in reversed(events) if event.text), "")
    languages = [event.language.value for event in final_events if event.language]
    final_confidence = min(
        (event.confidence for event in final_events if event.confidence is not None),
        default=None,
    )
    audio_start_ms = marks.get("audio_source_started_ms")
    first_interim_ms = next(
        (
            elapsed - audio_start_ms
            for event, elapsed in observed_events
            if audio_start_ms is not None and not event.is_final and event.text.strip()
        ),
        None,
    )
    first_stable_segment_ms = next(
        (
            elapsed - audio_start_ms
            for event, elapsed in observed_events
            if audio_start_ms is not None and event.segment_final
        ),
        None,
    )
    first_final_utterance_ms = next(
        (
            elapsed - audio_start_ms
            for event, elapsed in observed_events
            if audio_start_ms is not None and event.is_final
        ),
        None,
    )
    first_speech_started_ms = next(
        (
            elapsed - audio_start_ms
            for event, elapsed in observed_events
            if audio_start_ms is not None and event.speech_started
        ),
        None,
    )
    finalization_after_source_ms = (
        round(first_final_utterance_ms - marks["audio_source_completed_ms"], 1)
        if first_final_utterance_ms is not None and "audio_source_completed_ms" in marks
        else None
    )
    event_counts = {
        "interim": sum(not event.is_final and bool(event.text.strip()) for event in events),
        "stable_segment": sum(event.segment_final for event in events),
        "final_utterance": sum(event.is_final for event in events),
        "speech_started": sum(event.speech_started for event in events),
        "speech_final": sum(event.speech_final for event in events),
        "utterance_end": sum(event.utterance_end for event in events),
        "boundary_fallback": sum(event.boundary_fallback for event in events),
        "provider_metadata": sum(event.provider_event_type == "Metadata" for event in events),
        "start_of_turn": sum(event.provider_event_type == "StartOfTurn" for event in events),
        "end_of_turn": sum(event.provider_event_type == "EndOfTurn" for event in events),
        "eager_end_of_turn": sum(event.provider_event_type == "EagerEndOfTurn" for event in events),
        "turn_resumed": sum(event.provider_event_type == "TurnResumed" for event in events),
        "update": sum(event.provider_event_type == "Update" for event in events),
    }
    timeline = [
        {
            "elapsed_ms": round(elapsed - audio_start_ms, 1)
            if audio_start_ms is not None
            else None,
            "is_final_utterance": event.is_final,
            "is_stable_segment": event.segment_final,
            "speech_started": event.speech_started,
            "speech_final": event.speech_final,
            "utterance_end": event.utterance_end,
            "boundary_fallback": event.boundary_fallback,
            "provider_event_type": event.provider_event_type,
            "provider_metadata": event.provider_metadata,
            "has_text": bool(event.text.strip()),
            "revision": event.revision,
        }
        for event, elapsed in observed_events
    ]
    return {
        "transcript": final_text,
        "partial_transcript": partial_text if not final_text else "",
        "final_event_count": sum(event.is_final for event in events),
        "language": languages[-1] if languages else None,
        "confidence_min": final_confidence,
        "alternatives": [
            alternative for event in final_events for alternative in event.alternatives
        ],
        "final_events": [
            {
                "utterance_id": str(event.utterance_id),
                "revision": event.revision,
                "text": event.text,
                "alternatives": event.alternatives,
                "confidence": event.confidence,
                "language": event.language.value if event.language else None,
                "word_confidences": event.word_confidences,
                "started_at": event.started_at.isoformat() if event.started_at else None,
                "ended_at": event.ended_at.isoformat() if event.ended_at else None,
            }
            for event in final_events
        ],
        "latency_ms": round(elapsed_ms, 1),
        "total_elapsed_ms": round(elapsed_ms, 1),
        "audio_source_started_ms": round(marks["audio_source_started_ms"], 1)
        if "audio_source_started_ms" in marks
        else None,
        "audio_source_completed_ms": round(marks["audio_source_completed_ms"], 1)
        if "audio_source_completed_ms" in marks
        else None,
        "audio_source_duration_ms": round(len(pcm) / (rate * 2) * 1000, 1),
        "time_to_first_interim_ms": round(first_interim_ms, 1)
        if first_interim_ms is not None
        else None,
        "time_to_first_stable_segment_ms": round(first_stable_segment_ms, 1)
        if first_stable_segment_ms is not None
        else None,
        "time_to_final_utterance_ms": round(first_final_utterance_ms, 1)
        if first_final_utterance_ms is not None
        else None,
        "time_to_speech_started_ms": round(first_speech_started_ms, 1)
        if first_speech_started_ms is not None
        else None,
        "finalization_after_audio_source_ms": finalization_after_source_ms,
        "event_counts": event_counts,
        "event_timeline": timeline,
        "event_count": len(events),
        "status": "provider_error" if stream_error else "ok" if final_text else "missing_final",
        "error_type": type(stream_error).__name__ if stream_error else None,
        "provider_error": (str(stream_error.__cause__ or stream_error) if stream_error else None),
    }


async def _run(
    manifest_path: Path,
    output_path: Path,
    frame_bytes: int,
    *,
    provider: str,
    persist: bool,
) -> int:
    settings = Settings(stt_language="multi")
    if not settings.deepgram_api_key or not settings.deepgram_api_key.get_secret_value().strip():
        raise ValueError(
            "Add DEEPGRAM_API_KEY to yal_emi_voice_agent/.env before this live STT check"
        )
    manifest_root = manifest_path.resolve().parent
    rows = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not rows:
        raise ValueError("manifest has no rows")
    case_ids = [str(row.get("case_id") or Path(row["clip"]).stem) for row in rows]
    if len(set(case_ids)) != len(case_ids):
        raise ValueError("each manifest row needs a unique case_id or clip filename stem")
    if provider == "flux":
        adapter: STTAdapter = DeepgramFluxSTTAdapter(
            api_key=settings.deepgram_api_key.get_secret_value(),
            model=settings.deepgram_flux_stt_model,
            language_hints=tuple(settings.deepgram_flux_language_hints),
            sample_rate=settings.deepgram_stt_sample_rate,
            eot_threshold=settings.deepgram_flux_eot_threshold,
            eot_timeout_ms=settings.deepgram_flux_eot_timeout_ms,
            connect_timeout_seconds=settings.stt_timeout_seconds,
        )
        model_name = settings.deepgram_flux_stt_model
        provider_name = "deepgram_flux"
    else:
        adapter = DeepgramSTTAdapter(
            api_key=settings.deepgram_api_key.get_secret_value(),
            model=settings.deepgram_stt_model,
            sample_rate=settings.deepgram_stt_sample_rate,
            endpointing_ms=settings.deepgram_stt_endpointing_ms,
            utterance_end_ms=settings.deepgram_stt_utterance_end_ms,
            boundary_fallback_ms=settings.deepgram_stt_boundary_fallback_ms,
            connect_timeout_seconds=settings.stt_timeout_seconds,
        )
        model_name = settings.deepgram_stt_model
        provider_name = "deepgram"
    case_results = []
    slot_counts: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "eligible": 0})
    by_language: dict[str, list[dict[str, Any]]] = {}
    by_condition: dict[str, list[dict[str, Any]]] = {}
    database = Database.from_settings(settings) if persist else None
    evaluation_repository = SqlEvaluationRepository(database.sessions) if database else None
    eval_run_id = uuid4() if evaluation_repository else None
    started_at = datetime.now(UTC)
    try:
        if evaluation_repository and eval_run_id:
            await evaluation_repository.create_run(
                run_id=eval_run_id,
                started_at=started_at,
                model=model_name,
                provider=provider_name,
                prompt_version=f"stt-component-{provider}-v1",
                seed=None,
                metadata={
                    "suite_version": f"deepgram-{provider}-stt-component-v1",
                    "component": "stt",
                    "language_hints": (
                        settings.deepgram_flux_language_hints if provider == "flux" else []
                    ),
                    "eot_threshold": settings.deepgram_flux_eot_threshold
                    if provider == "flux"
                    else None,
                    "eot_timeout_ms": settings.deepgram_flux_eot_timeout_ms
                    if provider == "flux"
                    else None,
                    "sample_rate": settings.deepgram_stt_sample_rate,
                    "endpointing_ms": settings.deepgram_stt_endpointing_ms,
                    "utterance_end_ms": settings.deepgram_stt_utterance_end_ms,
                    "boundary_fallback_ms": settings.deepgram_stt_boundary_fallback_ms,
                    "case_count": len(rows),
                    "pass_semantics": (
                        "final transcript produced and all listed critical slots exact"
                    ),
                    "manifest_path": manifest_path.name,
                },
            )
        for row, case_id in zip(rows, case_ids, strict=True):
            clip = Path(row["clip"])
            if not clip.is_absolute():
                clip = manifest_root / clip
            try:
                # Match the product configuration: all utterances use Deepgram
                # multilingual mode. Manifest language is evaluation metadata only.
                hyp = await _transcribe(adapter, clip, frame_bytes, None)
            except Exception as exc:
                hyp = {
                    "transcript": "",
                    "final_event_count": 0,
                    "language": None,
                    "confidence_min": None,
                    "alternatives": [],
                    "final_events": [],
                    "latency_ms": None,
                    "total_elapsed_ms": None,
                    "time_to_first_interim_ms": None,
                    "time_to_first_stable_segment_ms": None,
                    "time_to_final_utterance_ms": None,
                    "finalization_after_audio_source_ms": None,
                    "event_counts": {},
                    "event_timeline": [],
                    "event_count": 0,
                    "status": "provider_or_fixture_error",
                    "error_type": type(exc).__name__,
                    "provider_error": str(exc),
                }
            reference = str(row["reference"])
            # Deepgram may render a spoken quantity as digits ("10,000") while
            # the reference uses words ("ten thousand"). Canonicalize both sides
            # before WER so formatting does not count as a recognition error.
            ref_words = normalize_wer_tokens(reference)
            hyp_words = normalize_wer_tokens(hyp["transcript"])
            # A missing final transcript is a scored recognition miss (empty hypothesis),
            # not a provider outage. Only actual provider/fixture errors are unscored.
            scoring_eligible = hyp["status"] in {"ok", "missing_final"}
            errors = word_edit_distance(ref_words, hyp_words) if scoring_eligible else None
            slot_results = {}
            for key, expected in (row.get("critical_slots") or {}).items():
                correct = (
                    critical_slot_matches(key, str(expected), hyp["transcript"])
                    if scoring_eligible
                    else None
                )
                slot_results[key] = correct
                if correct is not None:
                    slot_counts[key]["eligible"] += 1
                    slot_counts[key]["correct"] += int(correct)
            result = {
                "case_id": case_id,
                "clip": str(row["clip"]),
                "condition": str(row.get("condition") or "unspecified"),
                "reference_word_count": len(ref_words),
                "word_errors": errors,
                "wer": errors / len(ref_words) if ref_words and errors is not None else None,
                "critical_slot_results": slot_results,
                **hyp,
                "language": str(row.get("language") or "unknown"),
                "detected_language": hyp.get("language"),
            }
            result["passed"] = scoring_eligible and all(
                value is True for value in slot_results.values()
            )
            case_results.append(result)
            by_language.setdefault(result["language"], []).append(result)
            by_condition.setdefault(result["condition"], []).append(result)
            if evaluation_repository and eval_run_id:
                critical_slots_pass = all(slot_results.values())
                provider_ok = result["status"] == "ok"
                await evaluation_repository.save_case_result(
                    eval_run_id,
                    case_id,
                    {
                        "repetition": 1,
                        "expected": {
                            "transcript": reference,
                            "critical_slots": row.get("critical_slots") or {},
                        },
                        "actual": {
                            "transcript": result["transcript"],
                            "alternatives": result["alternatives"],
                            "language": result["detected_language"],
                            "condition": result["condition"],
                        },
                        "metrics": {
                            "component": "stt",
                            "wer": result["wer"],
                            "word_errors": result["word_errors"],
                            "reference_word_count": result["reference_word_count"],
                            "critical_slot_results": slot_results,
                            "confidence_min": result["confidence_min"],
                            "latency_ms": result["latency_ms"],
                            "time_to_first_interim_ms": result["time_to_first_interim_ms"],
                            "time_to_first_stable_segment_ms": result[
                                "time_to_first_stable_segment_ms"
                            ],
                            "time_to_final_utterance_ms": result["time_to_final_utterance_ms"],
                            "finalization_after_audio_source_ms": result[
                                "finalization_after_audio_source_ms"
                            ],
                            "event_counts": result["event_counts"],
                            "event_timeline": result["event_timeline"],
                            "status": result["status"],
                        },
                        "errors": [result.get("error_type")] if result.get("error_type") else [],
                        "passed": provider_ok and critical_slots_pass,
                    },
                )
        if evaluation_repository and eval_run_id:
            await evaluation_repository.complete_run(eval_run_id, datetime.now(UTC))
    finally:
        if database is not None:
            await database.close()

    wer_cases = [item for item in case_results if item["wer"] is not None]
    ref_count = sum(item["reference_word_count"] for item in wer_cases)
    total_errors = sum(item["word_errors"] for item in wer_cases)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "provider": provider_name,
        "eval_run_id": str(eval_run_id) if eval_run_id else None,
        "model": model_name,
        "protocol": "v2/listen" if provider == "flux" else "v1/listen",
        "language_hints": (settings.deepgram_flux_language_hints if provider == "flux" else []),
        "sample_rate": settings.deepgram_stt_sample_rate,
        "boundary_fallback_ms": (
            None if provider == "flux" else settings.deepgram_stt_boundary_fallback_ms
        ),
        "turn_detection": (
            {
                "eot_threshold": settings.deepgram_flux_eot_threshold,
                "eot_timeout_ms": settings.deepgram_flux_eot_timeout_ms,
                "eager_eot_enabled": False,
            }
            if provider == "flux"
            else {
                "endpointing_ms": settings.deepgram_stt_endpointing_ms,
                "utterance_end_ms": settings.deepgram_stt_utterance_end_ms,
                "fallback_ms": settings.deepgram_stt_boundary_fallback_ms,
            }
        ),
        "n_clips": len(case_results),
        "minimum_ten_clip_target_met": len(case_results) >= 10,
        "passed_clips": sum(bool(item["passed"]) for item in case_results),
        "failed_clips": sum(not item["passed"] for item in case_results),
        "unscored_clips": sum(item["wer"] is None for item in case_results),
        "wer_scored_clips": len(wer_cases),
        "wer": total_errors / ref_count if ref_count else None,
        "wer_normalization": (
            "unicode/punctuation plus English/Hindi spoken-number canonicalization"
        ),
        "critical_slot_accuracy": {
            key: {
                **counts,
                "accuracy": counts["correct"] / counts["eligible"] if counts["eligible"] else None,
            }
            for key, counts in slot_counts.items()
        },
        "language_groups": _group_summary(by_language),
        "condition_groups": _group_summary(by_condition),
        "latency_ms": {
            "p50": _percentile(
                [item["latency_ms"] for item in case_results if item["latency_ms"] is not None],
                50,
            ),
            "p90": _percentile(
                [item["latency_ms"] for item in case_results if item["latency_ms"] is not None],
                90,
            ),
        },
        "timing_ms": {
            name: {
                "p50": _percentile(
                    [item[name] for item in case_results if item.get(name) is not None], 50
                ),
                "p90": _percentile(
                    [item[name] for item in case_results if item.get(name) is not None], 90
                ),
                "n": sum(item.get(name) is not None for item in case_results),
            }
            for name in (
                "time_to_first_interim_ms",
                "time_to_first_stable_segment_ms",
                "time_to_final_utterance_ms",
                "finalization_after_audio_source_ms",
                "total_elapsed_ms",
            )
        },
        "event_counts": {
            name: sum(item.get("event_counts", {}).get(name, 0) for item in case_results)
            for name in (
                "interim",
                "stable_segment",
                "final_utterance",
                "speech_started",
                "speech_final",
                "utterance_end",
                "boundary_fallback",
                "provider_metadata",
                "start_of_turn",
                "end_of_turn",
                "eager_end_of_turn",
                "turn_resumed",
                "update",
            )
        },
        "results": case_results,
        "limitations": (
            "Synthetic component check; total elapsed time includes connection setup and "
            "playback-paced fixture audio and is not end-to-end agent latency. "
            "Time-to-event values "
            "start at the first audio frame. Final-minus-source-end can be negative when a final "
            "arrives before trailing silence in the fixture has finished playing; it is not "
            "Deepgram server processing time alone."
        ),
    }
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "results"}, ensure_ascii=False, indent=2
        )
    )
    print(f"report={output_path}")
    return 0


def _group_summary(groups: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    result = {}
    for name, entries in groups.items():
        wer_entries = [entry for entry in entries if entry["wer"] is not None]
        errors = sum(entry["word_errors"] for entry in wer_entries)
        ref_words = sum(entry["reference_word_count"] for entry in wer_entries)
        slots: dict[str, dict[str, int]] = {}
        for entry in entries:
            for slot, correct in entry["critical_slot_results"].items():
                counts = slots.setdefault(slot, {"correct": 0, "eligible": 0})
                if correct is not None:
                    counts["correct"] += int(correct)
                    counts["eligible"] += 1
        result[name] = {
            "n": len(entries),
            "wer": errors / ref_words if ref_words else None,
            "critical_slot_accuracy": {
                slot: {
                    **counts,
                    "accuracy": (
                        counts["correct"] / counts["eligible"] if counts["eligible"] else None
                    ),
                }
                for slot, counts in slots.items()
            },
            "timing_ms": {
                metric: {
                    "p50": _percentile(
                        [entry[metric] for entry in entries if entry.get(metric) is not None], 50
                    ),
                    "p90": _percentile(
                        [entry[metric] for entry in entries if entry.get(metric) is not None], 90
                    ),
                    "n": sum(entry.get(metric) is not None for entry in entries),
                }
                for metric in (
                    "time_to_first_interim_ms",
                    "time_to_first_stable_segment_ms",
                    "time_to_final_utterance_ms",
                    "finalization_after_audio_source_ms",
                    "total_elapsed_ms",
                )
            },
        }
    return result


def _percentile(values: list[float], percentile: int) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, (percentile * len(ordered) + 99) // 100 - 1))
    return round(ordered[index], 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifest", type=Path, help="JSONL manifest of synthetic PCM16 WAV fixtures"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--provider",
        choices=("nova", "flux"),
        default="nova",
        help="Deepgram model family to check (run both separately for comparison)",
    )
    parser.add_argument(
        "--frame-bytes",
        type=int,
        default=2560,
        help="streaming audio frame size; 2560 bytes is 80 ms at PCM16 16 kHz",
    )
    parser.add_argument(
        "--persist",
        action="store_true",
        help=(
            "persist per-clip rows in eval_runs/eval_case_runs "
            "(requires DATABASE_URL and migrated Postgres)"
        ),
    )
    args = parser.parse_args()
    output_path = args.output or (
        Path(__file__).resolve().parents[2] / "artifacts" / f"stt_component_{args.provider}.json"
    )
    if args.frame_bytes < 2 or args.frame_bytes % 2:
        parser.error("--frame-bytes must be an even integer of at least 2")
    try:
        raise SystemExit(
            asyncio.run(
                _run(
                    args.manifest,
                    output_path,
                    args.frame_bytes,
                    provider=args.provider,
                    persist=args.persist,
                )
            )
        )
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"STT evaluation failed: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
