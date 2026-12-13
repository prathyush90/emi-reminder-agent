from emi_agent.adapters.deepgram_flux_tts import DeepgramFluxTTSAdapter


def test_tts_keeps_one_shreya_model_across_language_arguments() -> None:
    adapter = DeepgramFluxTTSAdapter("test-key", model="flux-shreya-hi")
    english_request = adapter.stream_audio("Hello", language="en-IN")
    hindi_request = adapter.stream_audio("नमस्ते", language="hi-IN")

    assert english_request is not hindi_request
    assert adapter.model == "flux-shreya-hi"
    assert "model=flux-shreya-hi" in adapter.websocket_url()
    assert "sample_rate=24000" in adapter.websocket_url()


def test_tts_rejects_invalid_model_and_sample_rate() -> None:
    try:
        DeepgramFluxTTSAdapter("test-key", model="aura-2-test")
    except ValueError as exc:
        assert "flux-" in str(exc)
    else:
        raise AssertionError("Aura model must not be accepted by the Flux endpoint")

    try:
        DeepgramFluxTTSAdapter("test-key", sample_rate=11025)
    except ValueError as exc:
        assert "sample rate" in str(exc)
    else:
        raise AssertionError("unsupported sample rate must not be accepted")
