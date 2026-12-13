"""Validated application settings with provider-specific secret checks."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[2] / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    stt_provider: Literal["fake", "deepgram", "deepgram_flux"] = "deepgram_flux"
    llm_provider: Literal["fake", "ollama", "bedrock"] = "ollama"
    tts_provider: Literal["fake", "deepgram", "elevenlabs"] = "fake"

    deepgram_api_key: SecretStr | None = None
    deepgram_stt_model: str = "nova-3"
    # Deepgram Flux: "en" uses the English-only model, "multi"
    # the English + Hindi one, needed whenever a caller may speak Hindi.
    stt_language: Literal["en", "multi"] = "en"
    deepgram_flux_eot_threshold: float = 0.7
    deepgram_flux_eot_timeout_ms: int = 2000
    silence_first_nudge_after_ms: int = 7000
    silence_repeat_nudge_after_ms: int = 5000
    silence_max_nudges: int = 2
    deepgram_stt_sample_rate: int = 16000
    deepgram_stt_endpointing_ms: int = 500
    deepgram_stt_utterance_end_ms: int = 1000
    deepgram_stt_boundary_fallback_ms: int = 1500
    deepgram_tts_model: str = "flux-shreya-hi"
    deepgram_tts_sample_rate: int = 24000
    # ElevenLabs TTS (TTS_PROVIDER=elevenlabs): WebSocket input streaming, raw PCM out.
    elevenlabs_api_key: SecretStr | None = None
    elevenlabs_voice_id: str = ""
    # eleven_v4_turbo is not served on the streaming (stream-input) endpoint; flash v2.5 is.
    elevenlabs_tts_model: str = "eleven_flash_v2_5"
    # The browser plays 24 kHz PCM.
    elevenlabs_tts_sample_rate: int = 24000
    # Empty: the model detects the language from the text (en/hi mixes stay natural).
    elevenlabs_language_code: str = ""
    elevenlabs_auto_mode: bool = True
    elevenlabs_stability: float = 0.5
    elevenlabs_similarity_boost: float = 0.75
    elevenlabs_style: float = 0.0
    elevenlabs_use_speaker_boost: bool = True
    elevenlabs_speed: float = 1.0
    tone_judge_enabled: bool = False
    tone_judge_model: str = "llama3.1:8b"
    tone_judge_provider: Literal["ollama"] = "ollama"
    tone_judge_timeout_seconds: float = 30.0

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "llama3.1:8b"
    # How long Ollama keeps the model in GPU memory after a request ("30m", "-1" = always).
    ollama_keep_alive: str = "30m"
    # parallel: the reply starts at once, alongside the understand step, from the previous
    # turn's understanding; sequential: understand first, then reply (one more model wait).
    reply_mode: Literal["parallel", "sequential"] = "parallel"
    # Live calls: the verifier check commits only after this pause, so a caller who cuts in
    # ("…actually, it's 4821") leaves verification untouched and is heard as a new turn.
    verifier_grace_seconds: float = 1.0
    aws_region: str = "ap-south-1"
    bedrock_model_id: str | None = None

    database_url: SecretStr | None = None
    dashboard_database_url: SecretStr | None = None
    outbox_path: Path = Path("artifacts/outbox.jsonl")
    human_tone_ratings_path: Path = Path("../artifacts/tone_ratings.jsonl")
    tts_human_ratings_path: Path = Path("../artifacts/tts_human_ratings.jsonl")

    # The browser demo's mock payment-link tool waits this long, like a real service would.
    mock_payment_link_delay_seconds: float = 1.5

    llm_timeout_seconds: float = 12.0
    stt_timeout_seconds: float = 8.0
    tts_timeout_seconds: float = 10.0

    @property
    def deepgram_flux_stt_model(self) -> str:
        return f"flux-general-{self.stt_language}"

    @property
    def deepgram_flux_language_hints(self) -> tuple[str, ...]:
        # Only the multilingual model takes hints.
        return ("en", "hi") if self.stt_language == "multi" else ()

    @model_validator(mode="after")
    def validate_selected_provider(self) -> Settings:
        if self.tts_provider == "deepgram" and not self._has_secret(self.deepgram_api_key):
            raise ValueError("DEEPGRAM_API_KEY is required when TTS_PROVIDER=deepgram")
        if self.tts_provider == "elevenlabs":
            if not self._has_secret(self.elevenlabs_api_key):
                raise ValueError("ELEVENLABS_API_KEY is required when TTS_PROVIDER=elevenlabs")
            if not self.elevenlabs_voice_id.strip():
                raise ValueError("ELEVENLABS_VOICE_ID is required when TTS_PROVIDER=elevenlabs")
        if self.llm_provider == "bedrock" and not self.bedrock_model_id:
            raise ValueError("BEDROCK_MODEL_ID is required when LLM_PROVIDER=bedrock")
        if (
            min(
                self.llm_timeout_seconds,
                self.stt_timeout_seconds,
                self.tts_timeout_seconds,
                self.tone_judge_timeout_seconds,
            )
            <= 0
        ):
            raise ValueError("provider timeouts must be positive")
        if self.deepgram_stt_sample_rate not in {8000, 16000, 24000, 48000}:
            raise ValueError("Deepgram STT sample rate must be one of 8000, 16000, 24000, 48000")
        if self.deepgram_tts_sample_rate not in {8000, 16000, 24000, 32000, 44100, 48000}:
            raise ValueError("unsupported Deepgram TTS sample rate")
        if not 0.5 <= self.deepgram_flux_eot_threshold <= 1.0:
            raise ValueError("Deepgram Flux EOT threshold must be between 0.5 and 1.0")
        if not 500 <= self.deepgram_flux_eot_timeout_ms <= 60000:
            raise ValueError("Deepgram Flux EOT timeout must be between 500 and 60000 ms")
        if (
            self.silence_first_nudge_after_ms <= 0
            or self.silence_repeat_nudge_after_ms <= 0
            or self.silence_max_nudges < 1
        ):
            raise ValueError("silence nudge timing and count must be positive")
        if (
            self.deepgram_stt_endpointing_ms <= 0
            or self.deepgram_stt_utterance_end_ms <= 0
            or self.deepgram_stt_boundary_fallback_ms <= 0
        ):
            raise ValueError("Deepgram STT boundary durations must be positive")
        return self

    @staticmethod
    def _has_secret(value: SecretStr | None) -> bool:
        return value is not None and bool(value.get_secret_value().strip())
