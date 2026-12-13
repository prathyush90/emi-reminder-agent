#!/usr/bin/env python3
"""Exercise the real text-agent flow with local Ollama and fictional in-memory data."""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from emi_agent.adapters.fakes import (
    FakeBorrowerRepository,
    FakeCallRepository,
    FakePaymentLinkTool,
)
from emi_agent.adapters.ollama import OllamaAdapter
from emi_agent.application.session import open_call_session
from emi_agent.application.text_agent import TextCallAgent
from emi_agent.config import Settings
from emi_agent.domain import BorrowerRecord
from emi_agent.persistence.outbox import JsonlOutbox


async def run(args: argparse.Namespace) -> int:
    settings = Settings()
    borrower_data = json.loads(
        (Path(__file__).resolve().parents[1] / "data" / "borrowers.json").read_text(
            encoding="utf-8"
        )
    )
    borrowers = [BorrowerRecord.model_validate(row) for row in borrower_data]
    borrower = borrowers[args.borrower_index]
    call_id = uuid4()
    call_repository = FakeCallRepository()
    session = await open_call_session(
        FakeBorrowerRepository(borrowers),
        call_repository,
        borrower_id=borrower.borrower_id,
        call_id=call_id,
        started_at=datetime.now(UTC),
        language=borrower.preferred_language,
        provider="ollama",
        model=args.model or settings.ollama_model,
        prompt_version="emi-agent-prompt-v3",
    )
    adapter = OllamaAdapter(
        base_url=settings.ollama_base_url,
        model=args.model or settings.ollama_model,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    agent = TextCallAgent(
        session,
        adapter,
        FakePaymentLinkTool(),
        call_repository,
        JsonlOutbox(Path("/tmp/yal-emi-ollama-smoke-outbox.jsonl")),
    )
    replies = [await agent.start()]
    replies.append(await agent.handle_text("yes"))
    replies.append(await agent.handle_text(borrower.verification_value.get_secret_value()))
    replies.append(await agent.handle_text(args.caller_text))
    print("\n".join(f"Agent: {reply.response_text}" for reply in replies))
    print(json.dumps({"model": adapter.model, **adapter.last_metrics}, ensure_ascii=False))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--caller-text",
        default="I will pay on 20 December 2026. Please note my promise.",
        help="synthetic final caller utterance to send after the scripted verification",
    )
    parser.add_argument("--borrower-index", type=int, default=0)
    parser.add_argument("--model", help="defaults to OLLAMA_MODEL from local .env")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run(args)))


if __name__ == "__main__":
    main()
