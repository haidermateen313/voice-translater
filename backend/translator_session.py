"""Gemini Live Translate session wrapper, config builder, and driver protocol."""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

from google import genai
from google.genai import types

from backend.audio_pipeline import apply_fade_int16, int16_pcm_rms
from backend.config import FORBIDDEN_VOICE_PREFIXES

logger = logging.getLogger(__name__)

_CLIENT_CACHE: dict[tuple[str, str], genai.Client] = {}

_SECRET_RE = re.compile(
    r"(AQ\.\S+|Bearer\s+\S+|eyJ[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+|"
    r"x-goog-api-key[:=]\s*\S+|(?:api[_-]?key|key)(?:=|%3D|[\"']?\s*:\s*[\"']?)[^\s\"'&,;)]+|"
    r"auth_tokens/\S+|AIza[0-9A-Za-z\-_]{10,})",
    re.IGNORECASE,
)


def get_genai_client(api_key: str, api_version: str = "v1beta") -> genai.Client:
    """Return a cached `google.genai.Client` per (api_key, api_version)."""
    cache_key = (api_key, api_version)
    client = _CLIENT_CACHE.get(cache_key)
    if client is None:
        client = genai.Client(
            api_key=api_key,
            http_options={"api_version": api_version},
        )
        _CLIENT_CACHE[cache_key] = client
    return client


def _parse_start_sensitivity(value: str | None) -> types.StartSensitivity | None:
    if not value:
        return None
    norm = value.strip().upper()
    if norm in ("HIGH", "START_SENSITIVITY_HIGH"):
        return types.StartSensitivity.START_SENSITIVITY_HIGH
    if norm in ("LOW", "START_SENSITIVITY_LOW"):
        return types.StartSensitivity.START_SENSITIVITY_LOW
    if norm in ("UNSPECIFIED", "START_SENSITIVITY_UNSPECIFIED"):
        return types.StartSensitivity.START_SENSITIVITY_UNSPECIFIED
    raise ValueError(f"Unsupported vad_start_sensitivity: {value}")


def _parse_end_sensitivity(value: str | None) -> types.EndSensitivity | None:
    if not value:
        return None
    norm = value.strip().upper()
    if norm in ("HIGH", "END_SENSITIVITY_HIGH"):
        return types.EndSensitivity.END_SENSITIVITY_HIGH
    if norm in ("LOW", "END_SENSITIVITY_LOW"):
        return types.EndSensitivity.END_SENSITIVITY_LOW
    if norm in ("UNSPECIFIED", "END_SENSITIVITY_UNSPECIFIED"):
        return types.EndSensitivity.END_SENSITIVITY_UNSPECIFIED
    raise ValueError(f"Unsupported vad_end_sensitivity: {value}")


@dataclass
class TranslationOutput:
    """Normalized chunk/event yielded by a TranslatorDriver."""

    audio_24k: bytes | None = None
    input_transcript: str | None = None
    output_transcript: str | None = None
    interrupted: bool = False
    go_away: bool = False
    error: str | None = None
    ttfa_ms: float | None = None


def sanitize_error_message(message: str) -> str:
    """Strip API keys, bearer tokens, JWTs, and auth tokens from error text."""
    return _SECRET_RE.sub("<REDACTED>", str(message or ""))


def is_rate_limit_error(exc: BaseException | str) -> bool:
    """Return True if an exception or error message indicates HTTP/WS 429 / quota exhaustion."""
    text = str(exc).lower()
    return (
        "429" in text
        or "resource_exhausted" in text
        or "rate limit" in text
        or "quota" in text
        or "concurrency" in text
    )


def is_idle_close_error(exc: BaseException | str) -> bool:
    """Return True if an error looks like Gemini Live's silent 120s WS 1008 timeout."""
    text = str(exc).lower()
    return "1008" in text or "policy violation" in text or "inactivity" in text or "idle" in text


def classify_gemini_error(exc_or_msg: BaseException | str) -> tuple[str, bool, str]:
    """Classify a Gemini Live error into `(code, rate_limited, short_user_message)`."""
    raw = sanitize_error_message(str(exc_or_msg))
    text = raw.lower()
    if is_rate_limit_error(text):
        return (
            "rate_limit_429",
            True,
            "Gemini API limit full (429 RESOURCE_EXHAUSTED). Please wait or upgrade quota.",
        )
    if "1011" in text or "keepalive ping timeout" in text or "ping timeout" in text:
        return (
            "ws_timeout_1011",
            False,
            "Gemini connection timed out (1011); reconnecting...",
        )
    if "1006" in text or "abnormal closure" in text or "no close frame" in text:
        return (
            "ws_closed_1006",
            False,
            "Gemini connection dropped (1006); reconnecting...",
        )
    if is_idle_close_error(text):
        return (
            "idle_1008",
            False,
            "Gemini idle close (1008); will reopen on speech.",
        )
    if (
        "1007" in text
        or "invalid_argument" in text
        or "invalid argument" in text
        or "unauthenticated" in text
        or "permission_denied" in text
        or "not_found" in text
        or re.search(r"\b(400|401|403|404)\b", text)
    ):
        return (
            "invalid_config_1007",
            False,
            "Gemini invalid config or auth error. Check API key, model, and settings.",
        )
    return (
        "connection_error",
        False,
        "Gemini connection error; reconnecting...",
    )


def build_live_connect_config(
    target_lang: str,
    echo_target_language: bool = False,
    voice_name: str | None = None,
    system_instruction: str | None = None,
    enable_transcriptions: bool = True,
    vad_start_sensitivity: str | None = "HIGH",
    vad_end_sensitivity: str | None = "HIGH",
    vad_prefix_padding_ms: int | None = 20,
    vad_silence_duration_ms: int | None = 250,
) -> types.LiveConnectConfig:
    """Build a strictly validated LiveConnectConfig for `gemini-4-live-translate`."""
    cleaned_lang = (target_lang or "").strip().lower()
    if not cleaned_lang or cleaned_lang == "auto":
        raise ValueError(
            "target_lang must be a concrete language code (e.g. 'en', 'ur'), not 'auto'."
        )

    speech_config = None
    if voice_name is not None:
        cleaned_voice = voice_name.strip()
        lower_voice = cleaned_voice.lower()
        if any(lower_voice.startswith(prefix) for prefix in FORBIDDEN_VOICE_PREFIXES):
            raise ValueError(
                f"Forbidden custom voice identifier '{cleaned_voice}'. "
                "Use 'auto' (default instant voice replication) or a prebuilt voice name."
            )
        if cleaned_voice and lower_voice != "auto":
            speech_config = types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=cleaned_voice
                    )
                )
            )

    kwargs: dict[str, Any] = {
        "response_modalities": ["AUDIO"],
        "translation_config": types.TranslationConfig(
            target_language_code=cleaned_lang,
            echo_target_language=bool(echo_target_language),
        ),
    }

    if enable_transcriptions:
        kwargs["input_audio_transcription"] = types.AudioTranscriptionConfig()
        kwargs["output_audio_transcription"] = types.AudioTranscriptionConfig()

    if speech_config is not None:
        kwargs["speech_config"] = speech_config

    if system_instruction:
        kwargs["system_instruction"] = system_instruction

    aad_kwargs: dict[str, Any] = {}
    start_sens = _parse_start_sensitivity(vad_start_sensitivity)
    if start_sens is not None:
        aad_kwargs["start_of_speech_sensitivity"] = start_sens
    end_sens = _parse_end_sensitivity(vad_end_sensitivity)
    if end_sens is not None:
        aad_kwargs["end_of_speech_sensitivity"] = end_sens
    if vad_prefix_padding_ms is not None:
        aad_kwargs["prefix_padding_ms"] = int(vad_prefix_padding_ms)
    if vad_silence_duration_ms is not None:
        aad_kwargs["silence_duration_ms"] = int(vad_silence_duration_ms)
    if aad_kwargs:
        kwargs["realtime_input_config"] = types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(**aad_kwargs)
        )

    return types.LiveConnectConfig(**kwargs)


class TranslatorDriver(Protocol):
    """Transport driver interface enabling clean mock tests alongside GeminiLiveDriver."""

    async def connect(
        self,
        *,
        model: str,
        config: types.LiveConnectConfig,
    ) -> None: ...

    async def send_audio(self, pcm_16k: bytes) -> None: ...

    def receive(self) -> AsyncIterator[TranslationOutput]: ...

    async def close(self) -> None: ...


class GeminiLiveDriver:
    """Live driver backed by a cached `google.genai.Client(http_options={'api_version': 'v1beta'})`."""

    def __init__(self, api_key: str, api_version: str = "v1beta") -> None:
        self._api_key = api_key
        self._api_version = api_version
        self._client: genai.Client | None = None
        self._cm: Any = None
        self._ws: Any = None
        self._closed = False

    async def connect(
        self,
        *,
        model: str,
        config: types.LiveConnectConfig,
    ) -> None:
        if not self._api_key:
            raise ValueError("GEMINI_API_KEY is not configured.")
        self._closed = False
        self._client = get_genai_client(self._api_key, self._api_version)
        self._cm = self._client.aio.live.connect(model=model, config=config)
        self._ws = await self._cm.__aenter__()

    async def send_audio(self, pcm_16k: bytes) -> None:
        if self._ws is None or self._closed:
            return
        await self._ws.send_realtime_input(
            audio=types.Blob(data=pcm_16k, mime_type="audio/pcm;rate=16000")
        )

    async def receive(self) -> AsyncIterator[TranslationOutput]:
        if self._ws is None:
            return
        async for message in self._ws.receive():
            if self._closed:
                break
            output = self._parse_message(message)
            if output is not None:
                yield output

    @staticmethod
    def _parse_message(message: Any) -> TranslationOutput | None:
        audio_chunks: list[bytes] = []
        input_text: str | None = None
        output_text: str | None = None
        interrupted = False
        go_away = getattr(message, "go_away", None) is not None

        server_content = getattr(message, "server_content", None)
        if server_content is not None:
            interrupted = bool(getattr(server_content, "interrupted", False))

            # STRICT: read captions exclusively from transcription fields (never text parts).
            in_tr = getattr(server_content, "input_transcription", None)
            if in_tr is not None and getattr(in_tr, "text", None):
                input_text = in_tr.text

            out_tr = getattr(server_content, "output_transcription", None)
            if out_tr is not None and getattr(out_tr, "text", None):
                output_text = out_tr.text

            model_turn = getattr(server_content, "model_turn", None)
            parts = getattr(model_turn, "parts", None) or []
            for part in parts:
                inline = getattr(part, "inline_data", None)
                if inline is None:
                    continue
                mime_type = getattr(inline, "mime_type", None)
                if mime_type and not str(mime_type).lower().startswith("audio/pcm"):
                    continue
                data = getattr(inline, "data", None)
                if not data:
                    continue
                if isinstance(data, (bytes, bytearray, memoryview)):
                    audio_chunks.append(bytes(data))
                elif isinstance(data, str):
                    try:
                        audio_chunks.append(base64.b64decode(data))
                    except Exception:
                        continue

        if not (audio_chunks or input_text or output_text or interrupted or go_away):
            return None

        return TranslationOutput(
            audio_24k=(audio_chunks[0] if len(audio_chunks) == 1 else b"".join(audio_chunks))
            if audio_chunks
            else None,
            input_transcript=input_text,
            output_transcript=output_text,
            interrupted=interrupted,
            go_away=go_away,
        )

    async def close(self) -> None:
        self._closed = True
        cm = self._cm
        self._cm = None
        self._ws = None
        if cm is not None:
            try:
                await cm.__aexit__(None, None, None)
            except Exception as exc:
                logger.debug("Ignoring driver close error: %s", type(exc).__name__)


OutputCallback = Callable[[TranslationOutput], Awaitable[None]]
ErrorCallback = Callable[[str, bool], Awaitable[None]]  # (message, is_rate_limit)


class TranslatorSession:
    """Manages lifecycle, activity timestamps, TTFA measurement, and multi-turn receive loop."""

    def __init__(
        self,
        *,
        session_id: str,
        model: str,
        target_lang: str,
        echo_target_language: bool,
        voice_name: str | None,
        system_instruction: str | None,
        driver: TranslatorDriver,
        on_output: OutputCallback | None = None,
        on_error: ErrorCallback | None = None,
        auto_reconnect: bool = False,
        max_reconnects: int = 3,
        backoff_base_s: float = 0.5,
        silence_rms_threshold: float = 85.0,
        silence_hold_rms_threshold: float | None = None,
        silence_hang_seconds: float = 0.12,
        speech_rms_threshold: float = 150.0,
        vad_start_sensitivity: str | None = "HIGH",
        vad_end_sensitivity: str | None = "HIGH",
        vad_prefix_padding_ms: int | None = 20,
        vad_silence_duration_ms: int | None = 250,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.session_id = session_id
        self.model = model
        self.target_lang = target_lang
        self.echo_target_language = echo_target_language
        self.voice_name = voice_name
        self.system_instruction = system_instruction
        self._driver = driver
        self._on_output = on_output
        self._on_error = on_error
        self.auto_reconnect = auto_reconnect
        self.max_reconnects = max_reconnects
        self.backoff_base_s = backoff_base_s
        self.silence_rms_threshold = float(silence_rms_threshold)
        self.silence_hold_rms_threshold = (
            float(silence_hold_rms_threshold)
            if silence_hold_rms_threshold is not None
            else min(self.silence_rms_threshold, 50.0)
        )
        self.silence_hang_seconds = max(0.0, float(silence_hang_seconds))
        self.speech_rms_threshold = float(speech_rms_threshold)
        self._gate_open: bool = False
        self._gate_hang_until: float = 0.0
        self._fade_samples_24k: int = 72  # 3 ms @ 24 kHz
        self._clock = clock

        self.config = build_live_connect_config(
            target_lang=target_lang,
            echo_target_language=echo_target_language,
            voice_name=voice_name,
            system_instruction=system_instruction,
            enable_transcriptions=True,
            vad_start_sensitivity=vad_start_sensitivity,
            vad_end_sensitivity=vad_end_sensitivity,
            vad_prefix_padding_ms=vad_prefix_padding_ms,
            vad_silence_duration_ms=vad_silence_duration_ms,
        )

        self.started_at: float | None = None
        self.last_activity_ts: float = self._clock()
        self._last_send_ts: float | None = None
        self._first_send_ts: float | None = None
        self._waiting_for_ttfa: bool = False
        self._prev_input_was_speech: bool = False
        self._recv_task: asyncio.Task[None] | None = None
        self._close_lock = asyncio.Lock()
        self._running = False
        self._closed = False
        self.go_away_received = False

    @property
    def is_running(self) -> bool:
        return self._running and not self._closed

    def is_idle(self, timeout_s: float) -> bool:
        return (self._clock() - self.last_activity_ts) >= timeout_s

    def needs_rotation(self, max_session_s: float) -> bool:
        if self.started_at is None:
            return False
        return (self._clock() - self.started_at) >= max_session_s

    async def start(self) -> None:
        """Connect the driver and start receiving outputs in the background."""
        if self._running:
            return
        self._closed = False
        await self._driver.connect(model=self.model, config=self.config)
        now = self._clock()
        self.started_at = now
        self.last_activity_ts = now
        self._running = True
        self._recv_task = asyncio.create_task(
            self._receive_loop(),
            name=f"translator-recv-{self.session_id}",
        )

    async def send_audio(self, pcm_16k: bytes, is_speech: bool | None = None) -> bool:
        """Forward 16kHz mono int16 PCM audio and update activity/TTFA clocks.

        Pass precomputed `is_speech` from callers (e.g. RoomManager) to avoid redundant
        RMS calculation on the 20 ms hot path. NEVER propagates driver/WS exceptions.
        """
        if not self._running or self._closed or not pcm_16k:
            return False
        now = self._clock()
        prev_send = self._last_send_ts
        self._last_send_ts = now

        if is_speech is None:
            is_speech = (
                self.speech_rms_threshold <= 0
                or int16_pcm_rms(pcm_16k) >= self.speech_rms_threshold
            )
        if is_speech:
            self.last_activity_ts = now

        # Arm TTFA on speech-onset transition, first send, or after >=0.5s pause.
        speech_onset = is_speech and not self._prev_input_was_speech
        self._prev_input_was_speech = is_speech
        if not self._waiting_for_ttfa and (
            speech_onset or prev_send is None or (now - prev_send) >= 0.5
        ):
            self._first_send_ts = now
            self._waiting_for_ttfa = True

        try:
            await self._driver.send_audio(pcm_16k)
            return True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._running = False
            safe_exc = sanitize_error_message(str(exc))
            code, rate_limited, _ = classify_gemini_error(safe_exc)
            logger.warning(
                "Session %s send_audio error (%s): %s",
                self.session_id,
                code,
                type(exc).__name__,
            )
            if self._on_error is not None:
                try:
                    await self._on_error(f"{type(exc).__name__}: {safe_exc}", rate_limited)
                except Exception:
                    logger.debug("Ignoring _on_error callback failure in send_audio.")
            return False

    async def _receive_loop(self) -> None:
        attempts = 0
        consecutive_empty_eofs = 0
        while not self._closed:
            try:
                yielded_any = False
                async for output in self._driver.receive():
                    if self._closed:
                        return
                    yielded_any = True
                    consecutive_empty_eofs = 0
                    attempts = 0

                    # Hysteresis noise gate + 3 ms linear fades: kills Gemini's RMS 20-60
                    # comfort dithering ("radio hiss") while preserving soft trailing consonants.
                    if output.audio_24k and self.silence_rms_threshold > 0:
                        rms = int16_pcm_rms(output.audio_24k)
                        now_g = self._clock()
                        was_open = self._gate_open
                        if rms >= self.silence_rms_threshold:
                            self._gate_open = True
                            self._gate_hang_until = now_g + self.silence_hang_seconds
                        elif was_open and (
                            rms >= self.silence_hold_rms_threshold or now_g < self._gate_hang_until
                        ):
                            self._gate_open = True
                        else:
                            self._gate_open = False

                        if not self._gate_open:
                            if was_open:
                                output.audio_24k = apply_fade_int16(
                                    output.audio_24k,
                                    fade_out_samples=self._fade_samples_24k,
                                )
                            else:
                                output.audio_24k = None
                        elif not was_open:
                            output.audio_24k = apply_fade_int16(
                                output.audio_24k,
                                fade_in_samples=self._fade_samples_24k,
                            )

                    if (
                        output.audio_24k
                        or output.input_transcript
                        or output.output_transcript
                    ):
                        self.last_activity_ts = self._clock()

                    if output.audio_24k and self._waiting_for_ttfa and self._first_send_ts is not None:
                        output.ttfa_ms = round((self._clock() - self._first_send_ts) * 1000.0, 2)
                        self._waiting_for_ttfa = False
                        self._first_send_ts = None

                    if output.interrupted:
                        self._first_send_ts = None
                        self._last_send_ts = None
                        self._waiting_for_ttfa = False
                        self._prev_input_was_speech = False

                    if output.go_away:
                        self.go_away_received = True

                    if (
                        output.audio_24k is None
                        and not output.input_transcript
                        and not output.output_transcript
                        and not output.interrupted
                        and not output.go_away
                        and not output.error
                    ):
                        continue

                    if self._on_output is not None:
                        await self._on_output(output)

                # Multi-turn receive(): google-genai exits receive() after turn_complete.
                # Re-enter while not closed, guarding against tight EOF spin on dead streams.
                if self._closed:
                    return
                if not yielded_any:
                    consecutive_empty_eofs += 1
                    if consecutive_empty_eofs >= 3:
                        self._running = False
                        return
                    await asyncio.sleep(0.01)
                else:
                    consecutive_empty_eofs = 0
                continue
            except asyncio.CancelledError:
                return
            except Exception as exc:
                safe_exc = sanitize_error_message(str(exc))
                code, rate_limited, _ = classify_gemini_error(safe_exc)
                idle_closed = is_idle_close_error(safe_exc)
                err_name = type(exc).__name__
                msg = f"{err_name}: {safe_exc}"
                if rate_limited:
                    logger.warning("Session %s hit rate limit (429).", self.session_id)
                elif idle_closed:
                    logger.info("Session %s closed on idle timeout (WS 1008).", self.session_id)
                else:
                    logger.warning("Session %s receive error (%s): %s", self.session_id, code, err_name)

                if self._on_error is not None:
                    try:
                        await self._on_error(msg, rate_limited)
                    except Exception:
                        logger.debug("Ignoring _on_error callback failure in receive_loop.")

                if (
                    self._closed
                    or not self.auto_reconnect
                    or code == "invalid_config_1007"
                    or attempts >= self.max_reconnects
                ):
                    self._running = False
                    return

                attempts += 1
                delay = self.backoff_base_s * (2 ** (attempts - 1))
                await asyncio.sleep(delay)
                try:
                    await self._driver.close()
                    await self._driver.connect(model=self.model, config=self.config)
                    self.started_at = self._clock()
                    self.last_activity_ts = self._clock()
                except asyncio.CancelledError:
                    return
                except Exception as reconn_exc:
                    safe_reconn = sanitize_error_message(str(reconn_exc))
                    if self._on_error is not None:
                        try:
                            await self._on_error(
                                f"reconnect failed: {type(reconn_exc).__name__}: {safe_reconn}",
                                is_rate_limit_error(safe_reconn),
                            )
                        except Exception:
                            pass
                    if attempts >= self.max_reconnects:
                        self._running = False
                        return

    async def close(self) -> None:
        """Stop receiving and close the underlying driver cleanly (idempotent)."""
        async with self._close_lock:
            if self._closed:
                return
            self._closed = True
            self._running = False
            task = self._recv_task
            self._recv_task = None
            if task is not None and not task.done():
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
            await self._driver.close()
