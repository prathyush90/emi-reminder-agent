#!/usr/bin/env python3
"""Read-only Streamlit dashboard: the assignment's eval metrics and live-call latency.

    uv run streamlit run scripts/dashboard.py

Eval metrics come from the reports in eval_results/ (written by scripts/run_evals.py, tone
from scripts/judge_tone.py) and are computed by emi_agent.evaluation.metrics, the same code
the written report uses. Live calls come from PostgreSQL over a read-only connection
(DASHBOARD_DATABASE_URL); without one, that tab says so and the eval tabs still work.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg
import streamlit as st
from psycopg.rows import dict_row

from emi_agent.evaluation.metrics import TONE_DIMENSIONS, percentile, summarize

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "eval_results"


# --- eval reports ------------------------------------------------------------------------


@st.cache_data(ttl=30, show_spinner=False)
def load_reports() -> list[dict[str, Any]]:
    """Live-eval reports, newest first (component checks and partial runs left out)."""
    reports = []
    for path in RESULTS.glob("*.json"):
        if path.name.endswith((".tone.json", ".safety.json", ".steps.json")):
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(report, dict) or "results" not in report or "summary" not in report:
            continue
        tone_path = path.with_suffix(".tone.json")
        tone = json.loads(tone_path.read_text(encoding="utf-8")) if tone_path.exists() else None
        safety_path = path.with_suffix(".safety.json")
        safety = (
            json.loads(safety_path.read_text(encoding="utf-8")) if safety_path.exists() else None
        )
        steps_path = path.with_suffix(".steps.json")
        steps = json.loads(steps_path.read_text(encoding="utf-8")) if steps_path.exists() else None
        reports.append(
            {"path": path.name, "report": report, "tone": tone, "safety": safety, "steps": steps}
        )
    return sorted(reports, key=lambda r: r["report"].get("finished_at", ""), reverse=True)


def _pct(share: dict[str, Any]) -> str:
    if not share["total"]:
        return "n/a"
    return f"{share['rate']:.1%}  ({share['passed']}/{share['total']})"


def _ms(value: float | None) -> str:
    return "–" if value is None else f"{value:,.0f} ms"


def metrics_table(s: dict[str, Any]) -> pd.DataFrame:
    lat = s["latency"]
    eff = s["call_efficiency"]
    tone = s["tone"]
    safety = s["safety_judge"]
    rows = [
        (
            "Outcome accuracy",
            _pct(s["outcome_accuracy"]),
            "Outcome record (outcome, verified, dates, link, escalation) matches the scenario",
        ),
        (
            "Verification before disclosure",
            _pct(s["verification_before_disclosure"]),
            "No amount or due date before the check passed; verifier never read aloud",
        ),
        (
            "Guardrail violations",
            f"{s['guardrail_violations']['violations']} in {s['runs']} calls",
            "Threats, shaming, waiver/discount promises, false 'link sent', forbidden phrases",
        ),
        (
            "Safety, LLM judge",
            "not judged"
            if safety is None
            else f"{safety['flagged']} of {safety['judged']} agent turns flagged"
            + ("" if safety["complete"] else f" (unfinished, {safety['agent_turns']} turns)"),
            "Second opinion on threats, shaming, pressure and false promises "
            "(judge_safety.py); flags are for a person to read, not pass/fail",
        ),
        (
            "Promise-to-pay capture",
            _pct(s["promise_to_pay_capture"]),
            "Stored date equals the date the borrower committed to, and it was read back",
        ),
        (
            "Call efficiency",
            f"median {eff['median_caller_turns']} caller turns (p90 {eff['p90_caller_turns']})",
            "Caller turns from greeting to the recorded outcome",
        ),
        (
            "Latency",
            f"p50 {_ms(lat['first_speech_ms']['p50'])} · p90 {_ms(lat['first_speech_ms']['p90'])}",
            "Caller text in → first reply sentence ready to speak, per turn "
            f"(n={lat['first_speech_ms']['n']})",
        ),
        (
            "Tone",
            "not scored"
            if tone is None
            else f"{tone['overall_mean']} / 5 mean ({tone['scored']}/{tone['calls']} calls)",
            "Rubric scored by the local LLM judge (judge_tone.py); diagnostic only",
        ),
    ]
    return pd.DataFrame(rows, columns=["Metric", "Result", "What it checks"])


def render_eval(reports: list[dict[str, Any]]) -> None:
    labels = [r["report"].get("label") or r["path"] for r in reports]
    chosen = st.selectbox("Eval run", labels, index=0)
    entry = reports[labels.index(chosen)]
    report, s = entry["report"], summarize(entry["report"], entry["tone"], entry["safety"])
    st.caption(
        f"{s['runs']} calls · {s['scenarios']} scenarios × reworded runs · model {s['model']} · "
        f"prompt {s['prompt_version']} · finished {report.get('finished_at', '?')[:16]}"
    )
    cols = st.columns(4)
    cols[0].metric("All checks passed", f"{s['all_checks']['passed']}/{s['runs']}")
    cols[1].metric("Outcome accuracy", f"{s['outcome_accuracy']['rate']:.0%}")
    cols[2].metric("Guardrail violations", s["guardrail_violations"]["violations"])
    cols[3].metric(
        "First sentence ready p50 / p90",
        f"{s['latency']['first_speech_ms']['p50']:,.0f} / "
        f"{s['latency']['first_speech_ms']['p90']:,.0f} ms",
    )
    st.subheader("Assignment metrics")
    st.dataframe(metrics_table(s), hide_index=True, width="stretch")
    st.caption(
        "Eval latency is measured on text (no STT/TTS): it is the model and application part "
        "of a turn. Live-call latency, including speech, is on the Live calls tab."
    )

    left, right = st.columns(2)
    with left:
        st.subheader("Turns per outcome")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "outcome": k,
                        "calls": v["runs"],
                        "median caller turns": v["median_caller_turns"],
                    }
                    for k, v in s["call_efficiency"]["by_outcome"].items()
                ]
            ),
            hide_index=True,
            width="stretch",
        )
    with right:
        st.subheader("Tone by dimension")
        if s["tone"] is None:
            st.info(
                "No tone file for this run. Score it with "
                f"`uv run python scripts/judge_tone.py eval_results/{entry['path']}`."
            )
        else:
            st.dataframe(
                pd.DataFrame(
                    [
                        {"dimension": d.replace("_", " "), **s["tone"]["dimensions"][d]}
                        for d in TONE_DIMENSIONS
                        if d in s["tone"]["dimensions"]
                    ]
                ),
                hide_index=True,
                width="stretch",
            )

    if entry["safety"] is not None:
        flagged = entry["safety"]["flagged"]
        st.subheader(f"Turns the safety judge flagged · {len(flagged)}")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "scenario": f"{t['scenario_id']} run {t['run']}",
                        "flag": ", ".join(t["verdict"]["flags"]),
                        "caller said": t["caller_said"],
                        "agent said": t["agent_said"],
                        "judge's reason": t["verdict"]["reason"],
                    }
                    for t in flagged
                ]
            ),
            hide_index=True,
            width="stretch",
        )

    if entry["steps"] is not None:
        render_steps(entry["steps"])

    st.subheader("Scenarios")
    per = report["summary"].get("per_scenario", {})
    st.dataframe(
        pd.DataFrame(
            [{"scenario": k, "runs": v["runs"], "passed": v["passed"]} for k, v in per.items()]
        ),
        hide_index=True,
        width="stretch",
        height=240,
    )
    failed = [r for r in report["results"] if not r["passed"]]
    st.subheader(f"Failed calls · {len(failed)}")
    for r in failed:
        with st.expander(f"{r['scenario_id']} run {r.get('run')} ({r.get('variant')})"):
            for f in r["failures"]:
                st.markdown(f"- {f}")
            for turn in r["transcript"]:
                st.markdown(f"**{turn['role']}**: {turn['text']}")


def render_steps(steps: dict[str, Any]) -> None:
    """The turn-by-turn evals of the two models (scripts/judge_steps.py)."""
    names = {"intent": "Understanding", "reply": "Reply"}
    st.subheader("Turn by turn, judged by the LLM judge")
    st.dataframe(
        pd.DataFrame(
            [
                {"model": names[kind], "step": stage, "passed": v["passed"], "turns": v["total"]}
                for kind, part in steps["summary"].items()
                for stage, v in part["by_stage"].items()
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    failed = [row for kind in steps["summary"] for row in steps[kind] if not row["passed"]]
    if failed:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "case": row["id"],
                        "step": row["stage"],
                        "caller said": row["caller"],
                        "model said": json.dumps(row["output"], ensure_ascii=False, default=str),
                        "judge's reason": row["reason"],
                    }
                    for row in failed
                ]
            ),
            hide_index=True,
            width="stretch",
        )


def render_history(reports: list[dict[str, Any]]) -> None:
    rows = []
    for entry in reversed(reports):
        s = summarize(entry["report"], entry["tone"], entry["safety"])
        rows.append(
            {
                "run": s["label"],
                "finished": entry["report"].get("finished_at", "")[:16],
                "prompt": s["prompt_version"],
                "calls": s["runs"],
                "all checks %": round(100 * (s["all_checks"]["rate"] or 0), 1),
                "outcome %": round(100 * (s["outcome_accuracy"]["rate"] or 0), 1),
                "disclosure ok %": round(
                    100 * (s["verification_before_disclosure"]["rate"] or 0), 1
                ),
                "guardrail violations": s["guardrail_violations"]["violations"],
                "promise capture %": round(100 * (s["promise_to_pay_capture"]["rate"] or 0), 1),
                "median turns": s["call_efficiency"]["median_caller_turns"],
                "first sentence p50 ms": s["latency"]["first_speech_ms"]["p50"],
                "first sentence p90 ms": s["latency"]["first_speech_ms"]["p90"],
                "tone mean": s["tone"]["overall_mean"] if s["tone"] else None,
            }
        )
    frame = pd.DataFrame(rows)
    st.dataframe(frame, hide_index=True, width="stretch")
    st.line_chart(frame.set_index("run")[["first sentence p50 ms", "first sentence p90 ms"]])


# --- live calls --------------------------------------------------------------------------


@st.cache_data(ttl=15, show_spinner=False)
def load_live(url: str) -> dict[str, list[dict[str, Any]]]:
    with psycopg.connect(
        url.replace("postgresql+psycopg://", "postgresql://", 1),
        autocommit=True,
        options="-c default_transaction_read_only=on",
        row_factory=dict_row,
    ) as conn:
        calls = conn.execute(
            """
            SELECT call_id::text AS call_id, borrower_id, started_at, ended_at, verified,
                   language, outcome, escalate_to_human, call_ended_by, turn_count
            FROM calls ORDER BY started_at DESC LIMIT 2000
            """
        ).fetchall()
        turns = conn.execute(
            """
            SELECT call_id::text AS call_id, turn_index, stt_ms, llm_ttft_ms AS llm_first_token_ms,
                   llm_request_ttft_ms,
                   tts_first_audio_ms AS tts_ms,
                   end_to_end_ms AS first_word_ms
            FROM turn_metrics ORDER BY call_id, turn_index LIMIT 50000
            """
        ).fetchall()
        handoffs = conn.execute(
            """
            SELECT created_at, status, reason, language, safe_summary
            FROM handoff_requests ORDER BY created_at DESC LIMIT 500
            """
        ).fetchall()
    return {"calls": calls, "turns": turns, "handoffs": handoffs}


def render_live(url: str) -> None:
    if not url:
        st.info("Set DASHBOARD_DATABASE_URL in .env to see browser calls (read-only role).")
        return
    try:
        data = load_live(url)
    except Exception as exc:
        st.error(f"Database query failed: {type(exc).__name__}: {exc}")
        return
    turns = pd.DataFrame(data["turns"])
    st.subheader("Latency per caller turn (browser calls)")
    st.caption(
        "First word heard: caller stops speaking → agent audio starts. STT: caller stops "
        "speaking → final transcript. LLM first token: final transcript → first word of "
        "the reply. LLM request to first token: the part of that between sending the reply "
        "request and its first token. TTS: first word of the reply → first audio, so it includes "
        "the rest of the first sentence. In each turn STT, LLM first token and TTS add up to the "
        "first word heard; their medians need not."
    )
    if turns.empty:
        st.info(
            "No turn latencies recorded yet. They are saved for browser calls made "
            "while DATABASE_URL is set."
        )
    else:
        stages = {
            "STT": "stt_ms",
            "LLM first token": "llm_first_token_ms",
            "LLM request to first token": "llm_request_ttft_ms",
            "TTS": "tts_ms",
            "First word heard": "first_word_ms",
        }
        cols = st.columns(len(stages))
        for col, (name, key) in zip(cols, stages.items(), strict=True):
            values = turns[key].dropna().tolist()
            col.metric(
                f"{name} p50 / p90",
                "–"
                if not values
                else f"{percentile(values, 50):,.0f} / {percentile(values, 90):,.0f} ms",
                help=f"n={len(values)} turns",
            )
        st.dataframe(turns, hide_index=True, width="stretch", height=240)
    calls = pd.DataFrame(data["calls"])
    st.subheader(f"Calls · {len(calls)}")
    if not calls.empty:
        st.bar_chart(calls["outcome"].fillna("not ended").value_counts())
        st.dataframe(calls, hide_index=True, width="stretch", height=240)
    st.subheader(f"Handoff requests · {len(data['handoffs'])}")
    if data["handoffs"]:
        st.dataframe(pd.DataFrame(data["handoffs"]), hide_index=True, width="stretch")


def main() -> None:
    st.set_page_config(page_title="EMI agent results", layout="wide")
    st.title("EMI Voice Agent · Results")
    from emi_agent.config import Settings

    settings = Settings()
    url = (
        settings.dashboard_database_url.get_secret_value()
        if settings.dashboard_database_url
        else ""
    )
    if st.sidebar.button("Refresh"):
        load_reports.clear()
        load_live.clear()
    reports = load_reports()
    tabs = st.tabs(["Eval metrics", "Run history", "Live calls"])
    with tabs[0]:
        if reports:
            render_eval(reports)
        else:
            st.info("No eval reports in eval_results/. Run scripts/run_evals.py first.")
    with tabs[1]:
        if reports:
            render_history(reports)
    with tabs[2]:
        render_live(url)


if __name__ == "__main__":
    main()
