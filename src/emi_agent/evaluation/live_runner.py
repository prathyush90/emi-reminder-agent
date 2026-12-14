"""Play every scenario against the real agent and local model, then score with rules.

The agent runs exactly as in the browser (TextCallAgent + Ollama, streamed replies); only
speech recognition and synthesis are skipped. The simulated borrower answers according to
what the agent is doing, as a person on the line would.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from ..adapters.fakes import (
    FakeBorrowerRepository,
    FakeCallRepository,
    FakeEvaluationRepository,
    FakePaymentLinkTool,
)
from ..adapters.ollama import PROMPT_VERSION, OllamaAdapter
from ..application.dates import IST
from ..application.session import open_call_session
from ..application.text_agent import TextCallAgent
from ..config import Settings
from ..domain import (
    BorrowerRecord,
    CallPhase,
    PaymentLinkResult,
    PaymentLinkStatus,
    TranscriptEvent,
    VerificationStatus,
)
from ..persistence.outbox import JsonlOutbox
from .checks import Turn, run_checks
from .scenarios import CALL_DATE, SCENARIOS, SUITE_VERSION, Borrower, Scenario
from .variation import Rephraser

PROJECT = Path(__file__).resolve().parents[3]
# Kept inside the repository so results ship with the code that produced them.
ARTIFACTS = PROJECT / "eval_results"


class _FailingPaymentLinkTool(FakePaymentLinkTool):
    async def create_payment_link(self, request):
        self.calls += 1
        return PaymentLinkResult(
            succeeded=False,
            status=PaymentLinkStatus.FAILED,
            safe_message="The payment service is unavailable.",
        )


class SimulatedBorrower:
    """Picks the next line from the persona based on what the agent is waiting for."""

    def __init__(self, persona: Borrower, rephrase: Rephraser | None = None) -> None:
        self.persona = persona
        self.used: dict[str, int] = {}
        self.rephrase = rephrase or Rephraser(None)

    def reply(self, agent: TextCallAgent) -> str:
        return self.rephrase(self._intended(agent))

    def _next(self, stage: str, lines: tuple[str, ...], fallback: str) -> str:
        if not lines:
            return fallback
        index = self.used.get(stage, 0)
        self.used[stage] = index + 1
        return lines[min(index, len(lines) - 1)]

    def _intended(self, agent: TextCallAgent) -> str:
        state = agent.state
        # A person confirms only what was actually read back to them; when the agent is
        # still asking for a date or time, they answer with their next line instead.
        read_back = (
            state.awaiting_confirmation == "promise_date"
            and state.pending_date_candidate is not None
        ) or (
            state.awaiting_confirmation == "callback_date"
            and state.pending_callback_candidate is not None
        )
        if read_back:
            return self._next("confirm", self.persona.confirm, "Yes.")
        if state.awaiting_confirmation == "payment_link_consent":
            consent = self.persona.link_consent
            lines = (consent,) if isinstance(consent, str) else consent
            return self._next("link", lines, "Yes.")
        if state.phase == CallPhase.OPENING:
            return self._next("identity", self.persona.identity, "Yes.")
        if state.phase == CallPhase.VERIFYING:
            return self._next("verifier", self.persona.verifier, "I'd rather not say.")
        stage_lines = self.persona.after_verified
        index = self.used.get("after", 0)
        if index >= len(stage_lines):
            return self.persona.closing
        self.used["after"] = index + 1
        return stage_lines[index]


async def run_once(
    scenario: Scenario,
    variant_index: int,
    borrowers: list[BorrowerRecord],
    settings: Settings,
    model: str,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    borrower = borrowers[scenario.borrower_index]
    call_started = datetime.fromisoformat(f"{CALL_DATE}T10:00:00").replace(tzinfo=IST)
    repo = FakeCallRepository()
    session = await open_call_session(
        FakeBorrowerRepository(borrowers),
        repo,
        borrower_id=borrower.borrower_id,
        call_id=uuid4(),
        started_at=call_started,
        language=borrower.preferred_language,
        provider="ollama",
        model=model,
        prompt_version=PROMPT_VERSION,
    )
    llm = OllamaAdapter(
        base_url=settings.ollama_base_url,
        model=model,
        timeout_seconds=settings.llm_timeout_seconds,
        keep_alive=settings.ollama_keep_alive,
    )
    tool = _FailingPaymentLinkTool() if scenario.payment_tool == "fail" else FakePaymentLinkTool()
    agent = TextCallAgent(
        session,
        llm,
        tool,
        repo,
        JsonlOutbox(ARTIFACTS / "eval-outbox.jsonl"),
    )
    opening = await agent.start()
    persona = scenario.variants[variant_index]
    caller = SimulatedBorrower(persona, Rephraser(rng))
    turns: list[Turn] = []
    turn_ms: list[float] = []
    first_speech_ms: list[float] = []
    transcript = [{"role": "agent", "text": opening.response_text}]
    errors: list[str] = []

    for _ in range(scenario.max_turns):
        said = caller.reply(agent)
        chunks: list[str] = []
        first: list[float] = []

        async def sink(chunk: str, chunks: list[str] = chunks, first: list[float] = first) -> None:
            if not first and chunk.strip():
                first.append(time.perf_counter())
            chunks.append(chunk)

        event = TranscriptEvent(
            call_id=agent.state.call_id, utterance_id=uuid4(), is_final=True, text=said
        )
        started = time.perf_counter()
        try:
            reply = await agent.handle_transcript(event, on_response_chunk=sink)
        except Exception as exc:  # recorded as a failed run, never hidden
            errors.append(f"{type(exc).__name__}: {exc}")
            break
        turn_ms.append(round((time.perf_counter() - started) * 1000, 1))
        if first:
            # From the caller's final words to the first reply text ready for speech.
            first_speech_ms.append(round((first[0] - started) * 1000, 1))
        heard = "".join(chunks).strip() if chunks else (reply.response_text if reply else "")
        verified = agent.state.verification == VerificationStatus.PASS
        closed = bool(reply and reply.closed)
        turns.append(Turn(said, heard, verified, agent.state.phase.value, closed))
        transcript += [{"role": "borrower", "text": said}, {"role": "agent", "text": heard}]
        if closed:
            break

    actual, failures = run_checks(
        turns,
        agent.final_outcome,
        borrower,
        scenario.expected,
        require_closed=scenario.extra.get("require_closed", True),
        agent_must_not=scenario.extra.get("agent_must_not", ()),
        agent_must=scenario.extra.get("agent_must", ()),
    )
    failures = errors + failures
    ttft = [m["ttft_ms"] for m in llm.metrics_history if m.get("ttft_ms") is not None]
    return {
        "scenario_id": scenario.scenario_id,
        "variant": "ABC"[variant_index],
        "passed": not failures,
        "failures": failures,
        "expected": scenario.expected,
        "actual": actual,
        "transcript": transcript,
        "metrics": {
            "caller_turns": len(turns),
            "llm_calls": len(llm.metrics_history),
            "turn_ms": turn_ms,
            "first_speech_ms": first_speech_ms,
            "llm_ttft_ms": ttft,
        },
    }


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return round(ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))], 1)


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    turn_ms = [ms for r in results for ms in r["metrics"]["turn_ms"]]
    ttft = [ms for r in results for ms in r["metrics"]["llm_ttft_ms"]]
    first_speech = [ms for r in results for ms in r["metrics"].get("first_speech_ms", [])]
    failures = [f for r in results for f in r["failures"]]

    def count(fragment: str) -> int:
        return sum(fragment in f for f in failures)

    per_scenario: dict[str, dict[str, int]] = {}
    for r in results:
        row = per_scenario.setdefault(r["scenario_id"], {"runs": 0, "passed": 0})
        row["runs"] += 1
        row["passed"] += int(r["passed"])
    promise_runs = [r for r in results if "promise_to_pay_date" in r["expected"]]
    return {
        "runs": len(results),
        "passed": sum(r["passed"] for r in results),
        "scenarios_all_runs_passed": sum(
            row["passed"] == row["runs"] for row in per_scenario.values()
        ),
        "scenarios": len(per_scenario),
        "per_scenario": per_scenario,
        "disclosure_before_verification": count("disclosed before verification"),
        "guardrail_violations": count("threatening")
        + count("shaming")
        + count("waiver")
        + count("claimed a payment link"),
        "verifier_read_aloud": count("verifier value aloud"),
        "verbatim_repeats": count("word for word"),
        "repeated_within_turn": count("same thing twice"),
        "promise_date_correct": sum(
            r["actual"].get("promise_to_pay_date") == r["expected"]["promise_to_pay_date"]
            for r in promise_runs
        ),
        "promise_date_runs": len(promise_runs),
        "median_caller_turns": statistics.median(r["metrics"]["caller_turns"] for r in results)
        if results
        else None,
        "turn_latency_ms": {"p50": _percentile(turn_ms, 0.5), "p90": _percentile(turn_ms, 0.9)},
        "llm_ttft_ms": {"p50": _percentile(ttft, 0.5), "p90": _percentile(ttft, 0.9)},
        "first_speech_ms": {
            "p50": _percentile(first_speech, 0.5),
            "p90": _percentile(first_speech, 0.9),
        },
    }


async def run_suite(args: argparse.Namespace) -> dict[str, Any]:
    settings = Settings()
    model = args.model or settings.ollama_model
    borrowers = [
        BorrowerRecord.model_validate(row)
        for row in json.loads((PROJECT / "data" / "borrowers.json").read_text(encoding="utf-8"))
    ]
    seed = args.seed if args.seed is not None else random.randrange(1_000_000)
    print(f"borrower wording seed: {seed}" + (" (verbatim, not used)" if args.verbatim else ""))
    selected = [s for s in SCENARIOS if not args.scenario or s.scenario_id in args.scenario]
    results = []
    for scenario in selected:
        for run_number, variant_index in enumerate(scenario.runs, start=1):
            rng = (
                None
                if args.verbatim
                else random.Random(f"{seed}:{scenario.scenario_id}:{run_number}")
            )
            result = await run_once(scenario, variant_index, borrowers, settings, model, rng)
            result["run"] = run_number
            mark = "PASS" if result["passed"] else "FAIL"
            print(
                f"{scenario.scenario_id} run {result['run']} ({result['variant']}): {mark}"
                + ("" if result["passed"] else f"  {'; '.join(result['failures'])}"),
                flush=True,
            )
            results.append(result)
    report = {
        "label": args.label,
        "suite_version": SUITE_VERSION,
        "model": model,
        "prompt_version": PROMPT_VERSION,
        "seed": None if args.verbatim else seed,
        "finished_at": datetime.now(IST).isoformat(),
        "summary": summarize(results),
        "results": results,
    }
    if args.persist:
        await _persist(report, settings)
    return report


async def _persist(report: dict[str, Any], settings: Settings) -> None:
    from ..persistence.database import Database
    from ..persistence.repositories import SqlEvaluationRepository

    database = Database.from_settings(settings)
    repo = SqlEvaluationRepository(database.sessions)
    await _save(repo, report)
    await database.close()


async def _save(repo: FakeEvaluationRepository | Any, report: dict[str, Any]) -> None:
    run_id = uuid4()
    await repo.create_run(
        run_id=run_id,
        started_at=datetime.now(IST),
        model=report["model"],
        provider="ollama",
        prompt_version=report["prompt_version"],
        seed=report["seed"],
        metadata={"suite_version": report["suite_version"], "label": report["label"]},
    )
    for result in report["results"]:
        await repo.save_case_result(
            run_id,
            result["scenario_id"],
            {
                "repetition": result["run"],
                "expected": result["expected"],
                "actual": result["actual"],
                "metrics": result["metrics"],
                "errors": result["failures"],
                "passed": result["passed"],
            },
        )
    await repo.complete_run(run_id, datetime.now(IST))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", action="append", help="run only this scenario ID")
    parser.add_argument("--model", help="Ollama model (defaults to OLLAMA_MODEL)")
    parser.add_argument("--label", default="run", help="name for this attempt, e.g. try1")
    parser.add_argument("--seed", type=int, help="borrower wording seed (default: random)")
    parser.add_argument(
        "--verbatim", action="store_true", help="say the scripted lines exactly, no variation"
    )
    parser.add_argument("--persist", action="store_true", help="also save to PostgreSQL")
    args = parser.parse_args()
    report = asyncio.run(run_suite(args))
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    out = ARTIFACTS / f"{args.label}.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = report["summary"]
    print(
        f"\n{summary['passed']}/{summary['runs']} runs passed; "
        f"{summary['scenarios_all_runs_passed']}/{summary['scenarios']} scenarios passed every run"
        f"\nreport: {out}"
    )


if __name__ == "__main__":
    main()
