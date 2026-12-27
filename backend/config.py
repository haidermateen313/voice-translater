"""Application settings and shared constants."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

SUPPORTED_LANGUAGES: dict[str, dict[str, str]] = {
    "auto": {"name": "Auto-detect", "native": "Auto", "dir": "ltr"},
    "ur": {"name": "Urdu", "native": "اردو", "dir": "rtl"},
    "en": {"name": "English (US)", "native": "English", "dir": "ltr"},
    "ja": {"name": "Japanese", "native": "日本語", "dir": "ltr"},
    "zh": {"name": "Chinese (Mandarin)", "native": "中文", "dir": "ltr"},
    "es": {"name": "Spanish", "native": "Español", "dir": "ltr"},
    "fr": {"name": "French", "native": "Français", "dir": "ltr"},
    "de": {"name": "German", "native": "Deutsch", "dir": "ltr"},
    "ar": {"name": "Arabic", "native": "العربية", "dir": "rtl"},
    "hi": {"name": "Hindi", "native": "हिन्दी", "dir": "ltr"},
    "tr": {"name": "Turkish", "native": "Türkçe", "dir": "ltr"},
}

PREBUILT_VOICES: list[str] = [
    "auto",  # Omit speech_config to use default instant voice replication
    "Puck",
    "Charon",
    "Kore",
    "Fenrir",
    "Aoede",
]

FORBIDDEN_VOICE_PREFIXES: tuple[str, ...] = ("voice_", "voicekey_")
_VALID_VAD_SENSITIVITIES = frozenset(
    {
        "HIGH",
        "LOW",
        "UNSPECIFIED",
        "START_SENSITIVITY_HIGH",
        "START_SENSITIVITY_LOW",
        "START_SENSITIVITY_UNSPECIFIED",
        "END_SENSITIVITY_HIGH",
        "END_SENSITIVITY_LOW",
        "END_SENSITIVITY_UNSPECIFIED",
    }
)


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Gemini API
    gemini_api_key: str = ""
    gemini_model: str = "gemini-4-live-translate"
    gemini_fallback_model: str = "gemini-4-live"
    echo_target_language: bool = False
    # Low-latency automatic VAD knobs (verified accepted by gemini-4-live-translate)
    vad_start_sensitivity: str = "HIGH"
    vad_end_sensitivity: str = "HIGH"
    vad_prefix_padding_ms: int = Field(default=20, ge=0)
    vad_silence_duration_ms: int = Field(default=250, ge=0)
    # Open hysteresis noise gate for Gemini comfort dithering (RMS ~20-60 -> pure silence)
    gemini_silence_rms_threshold: float = Field(default=85.0, ge=0.0)
    # Speech energy threshold for gating idle reopen / half_duplex / activity clock
    speech_rms_threshold: float = Field(default=150.0, ge=0.0)
    # Pre-warm A->B and B->A sessions when the 2nd peer joins in full_duplex mode
    prewarm_sessions: bool = True

    # LiveKit SFU
    livekit_url: str = "ws://127.0.0.1:7880"
    # Optional client-facing WSS URL (e.g. Caddy reverse proxy on LAN Wi-Fi).
    livekit_public_url: str = ""
    livekit_api_key: str = "devkey"
    livekit_api_secret: str = "secret"

    # Security & resource limits
    app_access_code: str = ""
    cors_origins: str = "http://localhost:8000,http://127.0.0.1:8000"
    max_rooms: int = Field(default=20, ge=1)
    max_pending_per_room: int = Field(default=6, ge=1)
    max_peers_per_room: int = Field(default=2, ge=1)

    # Concurrency & session swap strategy
    duplex_mode: Literal["half_duplex", "full_duplex"] = "half_duplex"
    swap_mode: Literal["hard_swap", "blue_green"] = "hard_swap"

    # Lifecycle & audio pipeline
    idle_close_seconds: float = Field(default=90.0, gt=0.0)
    max_session_seconds: float = Field(default=3300.0, gt=0.0)
    default_ducking_level: float = Field(default=0.0, ge=0.0, le=1.0)
    bot_identity: str = "translator-bot"

    input_sample_rate: int = Field(default=16000, gt=0)
    output_sample_rate: int = Field(default=24000, gt=0)
    frame_ms: int = Field(default=20, gt=0)
    # Keep prebuffer at 20ms (1 frame onset jitter cushion) and max_buffer_ms=1200ms for 250ms bursts.
    prebuffer_ms: int = Field(default=20, ge=0)
    max_buffer_ms: int = Field(default=1200, gt=0)

    # Storage & logging
    profiles_dir: str = "profiles"
    logs_dir: str = "logs"
    enable_transcript_logging: bool = False

    @field_validator("vad_start_sensitivity", "vad_end_sensitivity")
    @classmethod
    def _validate_vad_sensitivity(cls, value: str) -> str:
        norm = (value or "").strip().upper()
        if norm not in _VALID_VAD_SENSITIVITIES:
            raise ValueError(f"Unsupported VAD sensitivity '{value}'. Use HIGH or LOW.")
        return norm

    @field_validator("cors_origins")
    @classmethod
    def _reject_wildcard_cors(cls, value: str) -> str:
        origins = [o.strip() for o in (value or "").split(",") if o.strip()]
        if "*" in origins:
            raise ValueError("Wildcard '*' is forbidden in CORS_ORIGINS.")
        return value

    @model_validator(mode="after")
    def _check_buffer_bounds(self) -> Settings:
        if self.prebuffer_ms > self.max_buffer_ms:
            raise ValueError("prebuffer_ms must be <= max_buffer_ms.")
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins into a clean list (never '*')."""
        origins = [o.strip() for o in self.cors_origins.split(",") if o.strip()]
        if "*" in origins:
            raise ValueError("Wildcard '*' is forbidden in CORS_ORIGINS.")
        return origins


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings and warn when running unprotected."""
    settings = Settings()
    if not settings.app_access_code:
        logger.warning(
            "APP_ACCESS_CODE is empty; auth protection is disabled (dev mode only)."
        )
    return settings
