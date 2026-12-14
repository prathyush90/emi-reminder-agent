"""Model speed: the warm-up reads the instructions early, and the reply's first token is timed."""

from __future__ import annotations

import asyncio
import json

import httpx

import emi_agent.adapters.ollama as ollama_module
from emi_agent.adapters.ollama import CONTEXT_TOKENS, OllamaAdapter
from emi_agent.adapters.ollama_prompts import INTERPRET_SCHEMA, INTERPRET_SYSTEM


def _serve(monkeypatch, handler) -> None:
    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        ollama_module.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
    )


async def test_warm_up_reads_the_instructions_a_real_turn_uses(monkeypatch):
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, text='{"message": {"content": "{}"}, "done": true}\n')

    _serve(monkeypatch, handler)
    adapter = OllamaAdapter(base_url="http://ollama.test", model="m")
    await adapter.warm_up()
    await adapter._request({"caller_said": "hi"}, INTERPRET_SCHEMA, system_prompt=INTERPRET_SYSTEM)

    warm, turn = sent
    assert warm["messages"][0] == turn["messages"][0]  # otherwise nothing read is reused
    # A different context size makes Ollama load the model a second time.
    assert warm["options"]["num_ctx"] == turn["options"]["num_ctx"] == CONTEXT_TOKENS
    assert warm["options"]["num_predict"] == 1


async def test_a_failed_warm_up_does_not_stop_the_call(monkeypatch):
    _serve(monkeypatch, lambda request: httpx.Response(500))
    await OllamaAdapter(base_url="http://ollama.test", model="m").warm_up()


async def test_first_token_time_is_the_reply_request_only(monkeypatch):
    """Request sent -> first token, for the streamed reply; the understanding call is not it."""

    async def slow_server(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.05)
        return httpx.Response(
            200, text='{"message": {"content": "{\\"response_text\\": \\"Hi\\"}"}, "done": true}\n'
        )

    _serve(monkeypatch, slow_server)
    adapter = OllamaAdapter(base_url="http://ollama.test", model="m")
    await adapter._request({}, INTERPRET_SCHEMA, system_prompt=INTERPRET_SYSTEM)
    assert adapter.reply_request_ttft_ms is None

    async def on_chunk(chunk: str) -> None:
        pass

    await adapter._request({}, INTERPRET_SCHEMA, system_prompt="reply", on_content_chunk=on_chunk)
    first = adapter.reply_request_ttft_ms
    assert 50 <= first < 1000
    await adapter._request({}, INTERPRET_SCHEMA, system_prompt="reply", on_content_chunk=on_chunk)
    assert adapter.reply_request_ttft_ms == first  # the turn's first reply counts
