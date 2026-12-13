"""Composition helpers for provider adapters."""

from __future__ import annotations

from ..config import Settings
from ..ports import STTAdapter, TTSAdapter
from .deepgram_flux_stt import DeepgramFluxSTTAdapter
from .deepgram_flux_tts import DeepgramFluxTTSAdapter
from .deepgram_stt import DeepgramSTTAdapter
from .elevenlabs_tts import ElevenLabsTTSAdapter, ElevenLabsVoiceSettings
from .fakes import FakeSTTAdapter


def create_stt_adapter(settings: Settings) -> STTAdapter:
    """Build the selected STT adapter from validated application settings."""
    if settings.stt_provider == "fake":
        return FakeSTTAdapter()
    if settings.deepgram_api_key is None:
        raise ValueError("DEEPGRAM_API_KEY is required for the selected STT provider")
    api_key = settings.deepgram_api_key.get_secret_value()
    if not api_key.strip():
        raise ValueError("DEEPGRAM_API_KEY is required for the selected STT provider")
    if settings.stt_provider == "deepgram_flux":
        return DeepgramFluxSTTAdapter(
            api_key=api_key,
            model=settings.deepgram_flux_stt_model,
            language_hints=settings.deepgram_flux_language_hints,
            sample_rate=settings.deepgram_stt_sample_rate,
            eot_threshold=settings.deepgram_flux_eot_threshold,
            eot_timeout_ms=settings.deepgram_flux_eot_timeout_ms,
            connect_timeout_seconds=settings.stt_timeout_seconds,
        )
    return DeepgramSTTAdapter(
        api_key=api_key,
        model=settings.deepgram_stt_model,
        sample_rate=settings.deepgram_stt_sample_rate,
        endpointing_ms=settings.deepgram_stt_endpointing_ms,
        utterance_end_ms=settings.deepgram_stt_utterance_end_ms,
        boundary_fallback_ms=settings.deepgram_stt_boundary_fallback_ms,
        connect_timeout_seconds=settings.stt_timeout_seconds,
    )


def create_tts_adapter(settings: Settings) -> TTSAdapter:
    """Build the selected TTS adapter from validated application settings."""
    if settings.tts_provider == "fake":
        from .fakes import FakeTTSAdapter

        return FakeTTSAdapter()
    if settings.tts_provider == "elevenlabs":
        if settings.elevenlabs_api_key is None:
            raise ValueError("ELEVENLABS_API_KEY is required for the selected TTS provider")
        return ElevenLabsTTSAdapter(
            settings.elevenlabs_api_key.get_secret_value(),
            voice_id=settings.elevenlabs_voice_id,
            model=settings.elevenlabs_tts_model,
            sample_rate=settings.elevenlabs_tts_sample_rate,
            language_code=settings.elevenlabs_language_code or None,
            auto_mode=settings.elevenlabs_auto_mode,
            voice_settings=ElevenLabsVoiceSettings(
                stability=settings.elevenlabs_stability,
                similarity_boost=settings.elevenlabs_similarity_boost,
                style=settings.elevenlabs_style,
                use_speaker_boost=settings.elevenlabs_use_speaker_boost,
                speed=settings.elevenlabs_speed,
            ),
            timeout_seconds=settings.tts_timeout_seconds,
        )
    if settings.deepgram_api_key is None:
        raise ValueError("DEEPGRAM_API_KEY is required for the selected TTS provider")
    return DeepgramFluxTTSAdapter(
        api_key=settings.deepgram_api_key.get_secret_value(),
        model=settings.deepgram_tts_model,
        sample_rate=settings.deepgram_tts_sample_rate,
        timeout_seconds=settings.tts_timeout_seconds,
    )
