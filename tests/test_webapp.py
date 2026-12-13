import httpx
import pytest

from emi_agent.webapp import app


@pytest.mark.asyncio
async def test_voice_demo_serves_secure_mic_instructions_and_synthetic_ids() -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/")

    assert response.status_code == 200
    assert "HTTPS" in response.text
    assert "demo-0001" in response.text


@pytest.mark.asyncio
async def test_voice_demo_serves_audio_worklet() -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        response = await client.get("/static/audio-worklet.js")

    assert response.status_code == 200
    assert "pcm16-downsampler" in response.text
