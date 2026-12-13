#!/usr/bin/env python3
"""Local Ollama streaming smoke test; measures client-observed time to first token."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime

SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["promise_to_pay"]},
        "promise_date": {"type": "string", "pattern": "^2026-12-16$"},
        "response_text": {"type": "string"},
    },
    "required": ["intent", "promise_date", "response_text"],
    "additionalProperties": False,
}

SYSTEM = (
    "You are a concise EMI reminder voice agent. The borrower is verified. "
    "Return only JSON matching the supplied schema. Do not add fields."
)
USER = (
    "The call date is 2026-12-11 in Asia/Kolkata. The borrower says: "
    "I promise to pay on 16 December 2026. Classify this promise and write "
    "a short respectful spoken acknowledgement."
)


def get_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.load(resp)


def loaded_models(base_url: str) -> set[str]:
    try:
        data = get_json(base_url.rstrip("/") + "/api/ps")
        return {str(item.get("name", "")) for item in data.get("models", [])}
    except Exception:
        return set()


def one_call(base_url: str, model: str, timeout: float) -> dict:
    url = base_url.rstrip("/") + "/api/chat"
    payload = {
        "model": model,
        "stream": True,
        "format": SCHEMA,
        "keep_alive": "10m",
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 96},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": USER},
        ],
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    first_token_s = None
    chunks: list[str] = []
    final: dict = {}
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        for raw_line in resp:
            if not raw_line.strip():
                continue
            item = json.loads(raw_line)
            content = item.get("message", {}).get("content", "")
            if content:
                if first_token_s is None:
                    first_token_s = time.perf_counter() - start
                chunks.append(content)
            if item.get("done"):
                final = item
    elapsed = time.perf_counter() - start
    text = "".join(chunks)
    parsed = None
    valid = False
    parse_error = None
    try:
        parsed = json.loads(text)
        valid = (
            parsed.get("intent") == "promise_to_pay"
            and parsed.get("promise_date") == "2026-12-16"
            and bool(parsed.get("response_text", "").strip())
        )
    except Exception as exc:
        parse_error = str(exc)
    return {
        "ttft_ms": round(first_token_s * 1000, 1) if first_token_s is not None else None,
        "total_ms": round(elapsed * 1000, 1),
        "load_ms": round(final.get("load_duration", 0) / 1_000_000, 1),
        "prompt_eval_ms": round(final.get("prompt_eval_duration", 0) / 1_000_000, 1),
        "prompt_eval_tokens": final.get("prompt_eval_count"),
        # Present in newer Ollama API responses; older server versions omit it.
        "prompt_eval_cached_tokens": final.get("prompt_eval_cached_count"),
        "eval_ms": round(final.get("eval_duration", 0) / 1_000_000, 1),
        "eval_tokens": final.get("eval_count"),
        "output": parsed if parsed is not None else text,
        "schema_and_expected_fields_ok": valid,
        "parse_error": parse_error,
    }


def cache_probe_call(base_url: str, model: str, user_turn: str, timeout: float) -> dict:
    """Measure cached-prefix reuse when only the newest caller turn changes."""
    stable_system = (
        "You are a concise EMI reminder agent. Be respectful and do not invent facts. "
        "The customer has already been identity-verified. The account currency is INR. "
        "Never ask for a full card number, PIN, or password. For a promise to pay, "
        "repeat the date clearly and acknowledge it in one short sentence. If the caller "
        "cannot pay, offer to connect them to a human agent. If the transcript is unclear, "
        "ask one brief clarification question. Keep every answer suitable for spoken audio."
    )
    stable_context = (
        "Call context: this is an outbound reminder for an overdue EMI. The account holder "
        "has completed verification. The caller prefers English. Today's date is "
        "2026-12-11 in Asia/Kolkata. Do not claim that a payment has been received; only "
        "record a future promise when the caller explicitly gives a date. Do not infer a "
        "date from an ambiguous phrase. The agent can record a promise or request a human "
        "handoff. Preserve these rules throughout the conversation."
    )
    payload = {
        "model": model,
        "stream": True,
        "keep_alive": "10m",
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 48},
        "messages": [
            {"role": "system", "content": stable_system},
            {"role": "user", "content": stable_context},
            {"role": "user", "content": user_turn},
        ],
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    start = time.perf_counter()
    first_token_s = None
    chunks: list[str] = []
    final: dict = {}
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        for raw_line in resp:
            if not raw_line.strip():
                continue
            item = json.loads(raw_line)
            content = item.get("message", {}).get("content", "")
            if content:
                if first_token_s is None:
                    first_token_s = time.perf_counter() - start
                chunks.append(content)
            if item.get("done"):
                final = item
    return {
        "ttft_ms": round(first_token_s * 1000, 1) if first_token_s is not None else None,
        "prompt_eval_tokens": final.get("prompt_eval_count"),
        "prompt_eval_cached_tokens": final.get("prompt_eval_cached_count"),
        "prompt_eval_ms": round(final.get("prompt_eval_duration", 0) / 1_000_000, 1),
        "output": "".join(chunks),
    }


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, int((pct / 100) * len(ordered) + 0.999999) - 1))
    return round(ordered[index], 1)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--runs", type=int, default=5, help="one initial call plus warm repeats")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--out", help="optional JSON report path")
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("--runs must be at least 2 (initial call plus one warm repeat)")

    try:
        tags = get_json(args.base_url.rstrip("/") + "/api/tags")
    except Exception as exc:
        print(
            f"Ollama is not reachable at {args.base_url}: {exc}\n"
            "Start the local Ollama server, then rerun this smoke test.",
            file=sys.stderr,
        )
        return 2

    installed = {str(item.get("name", "")) for item in tags.get("models", [])}
    if args.model not in installed and not any(
        name.startswith(args.model + ":") for name in installed
    ):
        print(
            f"Model {args.model!r} is not installed. Pull it, then rerun this smoke test.",
            file=sys.stderr,
        )
        return 2

    results = []
    for index in range(args.runs):
        loaded = loaded_models(args.base_url)
        was_loaded = any(name == args.model or name.startswith(args.model + ":") for name in loaded)
        try:
            result = one_call(args.base_url, args.model, args.timeout)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            print(f"Run {index + 1} failed: {exc}", file=sys.stderr)
            return 3
        result.update({"run": index + 1, "start_state": "warm" if was_loaded else "cold"})
        results.append(result)
        print(json.dumps(result, ensure_ascii=False))

    cache_probe = []
    for user_turn in (
        "I promise to pay on 16 December 2026. Acknowledge the promise briefly.",
        "I promise to pay on 18 December 2026. Acknowledge the promise briefly.",
    ):
        cache_probe.append(cache_probe_call(args.base_url, args.model, user_turn, args.timeout))
        print("CACHE_PROBE " + json.dumps(cache_probe[-1], ensure_ascii=False))

    warm = [
        r["ttft_ms"] for r in results if r["start_state"] == "warm" and r["ttft_ms"] is not None
    ]
    all_ttft = [r["ttft_ms"] for r in results if r["ttft_ms"] is not None]
    summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "base_url": args.base_url,
        "model": args.model,
        "runs": len(results),
        "cold_or_unloaded_ttft_ms": [r["ttft_ms"] for r in results if r["start_state"] == "cold"],
        "warm_ttft_p50_ms": percentile(warm, 50),
        "warm_ttft_p90_ms": percentile(warm, 90),
        "all_ttft_p50_ms": percentile(all_ttft, 50),
        "all_ttft_p90_ms": percentile(all_ttft, 90),
        "total_latency_p50_ms": percentile([r["total_ms"] for r in results], 50),
        "structured_result_passes": sum(bool(r["schema_and_expected_fields_ok"]) for r in results),
        "changed_caller_turn_prefix_cache_probe": cache_probe,
        "results": results,
    }
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False))
    if args.out:
        from pathlib import Path

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as stream:
            json.dump(summary, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    return 0 if summary["structured_result_passes"] == len(results) else 4


if __name__ == "__main__":
    raise SystemExit(main())
