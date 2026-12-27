"""Unit tests for backend.translator_session."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest

from backend.translator_session import (
    GeminiLiveDriver,
    TranslationOutput,
    TranslatorSession,
    build_live_connect_config,
    classify_gemini_error,
)


class FakeDriver:
    """In-memory TranslatorDriver for lifecycle, TTFA, and error tests."""

    def __init__(self, outputs: list[TranslationOutput] | None = None, fail_exc: Exception | None = None):
        self.outputs = list(outputs or [])
        self.fail_exc = fail_exc
        self.connected = False
        self.closed = False
        self.sent_chunks: list[bytes] = []
        self.connect_calls = 0

    async def connect(self, *, model: str, config: object) -> None:
        self.connect_calls += 1
        self.connected = True
        self.closed = False

    async def send_audio(self, pcm_16k: bytes) -> None:
        self.sent_chunks.append(pcm_16k)

    async def receive(self) -> AsyncIterator[TranslationOutput]:
        if self.fail_exc is not None:
            raise self.fail_exc
        while self.outputs:
            item = self.outputs.pop(0)
            await asyncio.sleep(0)
            yield item

    async def close(self) -> None:
        self.closed = True
        self.connected = False


def test_build_live_connect_config_strict_audio_and_auto_voice():
    cfg = build_live_connect_config(
        target_lang="en",
        echo_target_language=False,
        voice_name="auto",
        system_instruction="Keep API and invoice verbatim.",
    )
    assert list(cfg.response_modalities or []) == ["AUDIO"]
    assert cfg.translation_config is not None
    assert cfg.translation_config.target_language_code == "en"
    assert cfg.translation_config.echo_target_language is False
    assert cfg.speech_config is None
    assert cfg.input_audio_transcription is not None
    assert cfg.output_audio_transcription is not None
    assert cfg.system_instruction == "Keep API and invoice verbatim."
    assert cfg.realtime_input_config is not None
    aad = cfg.realtime_input_config.automatic_activity_detection
    assert aad is not None
    assert aad.start_of_speech_sensitivity is not None
    assert aad.start_of_speech_sensitivity.value == "START_SENSITIVITY_HIGH"
    assert aad.end_of_speech_sensitivity is not None
    assert aad.end_of_speech_sensitivity.value == "END_SENSITIVITY_HIGH"
    assert aad.prefix_padding_ms == 20
    assert aad.silence_duration_ms == 250


@pytest.mark.asyncio
async def test_session_filters_silence_chunks_and_arms_ttfa_on_audible_audio():
    now = [10.0]
    received: list[TranslationOutput] = []

    async def on_output(out: TranslationOutput) -> None:
        received.append(out)

    # 250ms pure silence (RMS=0) followed by 250ms audible PCM (RMS~5000).
    silent_250ms = b"\x00\x00" * 6000
    audible_250ms = (b"\x88\x13") * 6000  # int16 value 5000
    driver = FakeDriver(
        outputs=[
            TranslationOutput(audio_24k=silent_250ms),
            TranslationOutput(audio_24k=audible_250ms),
        ]
    )
    session = TranslatorSession(
        session_id="s-silence",
        model="gemini-4-live-translate",
        target_lang="en",
        echo_target_language=False,
        voice_name="auto",
        system_instruction=None,
        driver=driver,
        on_output=on_output,
        silence_rms_threshold=80.0,
        clock=lambda: now[0],
    )
    await session.start()
    now[0] = 10.1
    await session.send_audio(b"\x88\x13" * 320)
    now[0] = 10.45
    await asyncio.sleep(0.02)

    # Only the audible chunk should be emitted, with 3ms fade-in ramp and TTFA measured.
    assert len(received) == 1
    assert received[0].audio_24k is not None
    assert len(received[0].audio_24k) == len(audible_250ms)
    assert received[0].audio_24k[:2] == b"\x00\x00"  # starts smoothly from 0 (fade-in)
    assert received[0].audio_24k[200:] == audible_250ms[200:]  # full amplitude after fade-in
    assert received[0].ttfa_ms == pytest.approx(350.0, abs=1.0)
    await session.close()


def test_build_live_connect_config_prebuilt_voice():
    cfg = build_live_connect_config(target_lang="ur", voice_name="Kore")
    assert cfg.speech_config is not None
    assert cfg.speech_config.voice_config is not None
    assert cfg.speech_config.voice_config.prebuilt_voice_config is not None
    assert cfg.speech_config.voice_config.prebuilt_voice_config.voice_name == "Kore"


@pytest.mark.parametrize("bad_voice", ["voice_abc123", "voicekey_xyz", "VOICE_test"])
def test_build_live_connect_config_rejects_forbidden_voice_prefixes(bad_voice: str):
    with pytest.raises(ValueError):
        build_live_connect_config(target_lang="en", voice_name=bad_voice)


def test_build_live_connect_config_rejects_auto_target_lang():
    with pytest.raises(ValueError):
        build_live_connect_config(target_lang="auto")


def test_gemini_driver_parse_message_strict_transcriptions():
    msg = SimpleNamespace(
        go_away=object(),
        server_content=SimpleNamespace(
            interrupted=True,
            input_transcription=SimpleNamespace(text="سلام"),
            output_transcription=SimpleNamespace(text="Hello"),
            model_turn=SimpleNamespace(
                parts=[
                    # Non-audio text part MUST be ignored for captions
                    SimpleNamespace(text="SHOULD_NOT_BE_CAPTION", inline_data=None),
                    SimpleNamespace(text=None, inline_data=SimpleNamespace(data=b"\x01\x02\x03\x04")),
                ]
            ),
        ),
    )
    out = GeminiLiveDriver._parse_message(msg)
    assert out is not None
    assert out.audio_24k == b"\x01\x02\x03\x04"
    assert out.input_transcript == "سلام"
    assert out.output_transcript == "Hello"
    assert out.interrupted is True
    assert out.go_away is True


@pytest.mark.asyncio
async def test_session_streaming_ttfa_and_idle():
    now = [100.0]

    def fake_clock() -> float:
        return now[0]

    received: list[TranslationOutput] = []

    async def on_output(out: TranslationOutput) -> None:
        received.append(out)

    driver = FakeDriver(
        outputs=[
            TranslationOutput(audio_24k=b"\x88\x13" * 480, input_transcript="hi", output_transcript="سلام"),
        ]
    )
    session = TranslatorSession(
        session_id="s1",
        model="gemini-4-live-translate",
        target_lang="ur",
        echo_target_language=False,
        voice_name="auto",
        system_instruction="Interpret.",
        driver=driver,
        on_output=on_output,
        clock=fake_clock,
    )
    await session.start()
    now[0] = 100.2
    await session.send_audio(b"\x01\x00" * 320)
    now[0] = 100.55
    await asyncio.sleep(0.02)

    assert len(received) == 1
    assert received[0].ttfa_ms == pytest.approx(350.0, abs=1.0)
    assert session.is_idle(90.0) is False
    now[0] = 200.0
    assert session.is_idle(90.0) is True
    await session.close()
    assert driver.closed is True


@pytest.mark.asyncio
async def test_session_reports_429_and_1008_errors():
    errors: list[tuple[str, bool]] = []

    async def on_error(msg: str, rate_limited: bool) -> None:
        errors.append((msg, rate_limited))

    driver_429 = FakeDriver(fail_exc=RuntimeError("HTTP 429 RESOURCE_EXHAUSTED"))
    s_429 = TranslatorSession(
        session_id="s429",
        model="gemini-4-live-translate",
        target_lang="en",
        echo_target_language=False,
        voice_name=None,
        system_instruction=None,
        driver=driver_429,
        on_error=on_error,
    )
    await s_429.start()
    await asyncio.sleep(0.02)
    await s_429.close()
    assert any(rl for _, rl in errors)

    errors.clear()
    driver_1008 = FakeDriver(fail_exc=RuntimeError("WebSocket closed 1008 policy violation"))
    s_1008 = TranslatorSession(
        session_id="s1008",
        model="gemini-4-live-translate",
        target_lang="en",
        echo_target_language=False,
        voice_name=None,
        system_instruction=None,
        driver=driver_1008,
        on_error=on_error,
    )
    await s_1008.start()
    await asyncio.sleep(0.02)
    await s_1008.close()
    assert any("1008" in msg and not rl for msg, rl in errors)


def test_classify_gemini_error_and_secret_sanitization():
    code, rl, msg = classify_gemini_error("HTTP 429 RESOURCE_EXHAUSTED api_key=AIzaSySecret123456789")
    assert code == "rate_limit_429"
    assert rl is True
    assert "429" in msg
    assert "AIzaSySecret" not in msg

    code_aq, rl_aq, _ = classify_gemini_error("401 Unauthorized AQ.SecretTokenValue999 Bearer tok123")
    assert code_aq == "invalid_config_1007"
    assert rl_aq is False
    from backend.translator_session import sanitize_error_message
    cleaned = sanitize_error_message("AQ.AbCdEf123 Bearer mytok x-goog-api-key: foo")
    assert "AQ.AbCdEf123" not in cleaned
    assert "mytok" not in cleaned
    assert "foo" not in cleaned

    assert classify_gemini_error("sent 1011 (internal error) keepalive ping timeout")[0] == "ws_timeout_1011"
    assert classify_gemini_error("1006 None. abnormal closure [internal]")[0] == "ws_closed_1006"
    assert classify_gemini_error("no close frame received or sent")[0] == "ws_closed_1006"
    assert classify_gemini_error("1008 inactivity timeout")[0] == "idle_1008"
    assert classify_gemini_error("1007 INVALID_ARGUMENT")[0] == "invalid_config_1007"
    assert classify_gemini_error("boom")[0] == "connection_error"


@pytest.mark.asyncio
async def test_session_receive_loop_survives_multi_turn_exit():
    class TwoTurnDriver(FakeDriver):
        def __init__(self):
            super().__init__()
            self._turn = 0

        async def receive(self) -> AsyncIterator[TranslationOutput]:
            self._turn += 1
            if self._turn == 1:
                yield TranslationOutput(audio_24k=b"\x88\x13" * 480, output_transcript="Turn 1")
                return  # Simulates google-genai exiting receive() after turn_complete!
            if self._turn == 2:
                yield TranslationOutput(audio_24k=b"\x88\x13" * 480, output_transcript="Turn 2")
                return
            await asyncio.sleep(0.05)

    received: list[TranslationOutput] = []

    async def on_output(out: TranslationOutput) -> None:
        received.append(out)

    sess = TranslatorSession(
        session_id="s-multi",
        model="gemini-4-live-translate",
        target_lang="en",
        echo_target_language=False,
        voice_name="auto",
        system_instruction=None,
        driver=TwoTurnDriver(),
        on_output=on_output,
    )
    await sess.start()
    await asyncio.sleep(0.03)
    assert [o.output_transcript for o in received] == ["Turn 1", "Turn 2"]
    assert sess.is_running is True
    await sess.close()


@pytest.mark.asyncio
async def test_session_hysteresis_noise_gate_kills_comfort_hiss_keeps_soft_tail():
    now = [0.0]
    received: list[TranslationOutput] = []

    async def on_output(out: TranslationOutput) -> None:
        received.append(out)

    dither_rms40 = (b"\x28\x00") * 6000   # int16=40 (< 85 open, < 50 hold) -> dropped when closed
    speech_rms200 = (b"\xc8\x00") * 6000  # int16=200 (>= 85 open) -> opens gate w/ fade-in
    tail_rms60 = (b"\x3c\x00") * 6000     # int16=60 (>= 50 hold) -> kept smoothly!
    driver = FakeDriver(
        outputs=[
            TranslationOutput(audio_24k=dither_rms40),
            TranslationOutput(audio_24k=speech_rms200),
            TranslationOutput(audio_24k=tail_rms60),
            TranslationOutput(audio_24k=dither_rms40),
        ]
    )
    sess = TranslatorSession(
        session_id="s-gate",
        model="gemini-4-live-translate",
        target_lang="en",
        echo_target_language=False,
        voice_name="auto",
        system_instruction=None,
        driver=driver,
        on_output=on_output,
        silence_rms_threshold=85.0,
        silence_hold_rms_threshold=50.0,
        silence_hang_seconds=0.05,
        clock=lambda: now[0],
    )
    await sess.start()
    await asyncio.sleep(0.03)
    # Chunk 0 (RMS 40 before speech) dropped; chunks 1 (200) & 2 (60 soft tail) kept;
    # chunk 3 (40 inside hang window) still kept softly.
    assert len(received) == 3
    await sess.close()


@pytest.mark.asyncio
async def test_send_audio_swallows_ws_disconnect_and_reports_error():
    errors: list[tuple[str, bool]] = []

    async def on_error(msg: str, rate_limited: bool) -> None:
        errors.append((msg, rate_limited))

    class DyingSendDriver(FakeDriver):
        async def send_audio(self, pcm_16k: bytes) -> None:
            raise RuntimeError("sent 1011 (internal error) keepalive ping timeout; api_key=AIzaSySecret999999")

    session = TranslatorSession(
        session_id="s-die",
        model="gemini-4-live-translate",
        target_lang="en",
        echo_target_language=False,
        voice_name="auto",
        system_instruction=None,
        driver=DyingSendDriver(),
        on_error=on_error,
    )
    await session.start()
    sent = await session.send_audio(b"\x88\x13" * 320)
    assert sent is False
    assert session.is_running is False
    assert len(errors) == 1
    assert "1011" in errors[0][0]
    assert "AIzaSySecret999999" not in errors[0][0]
    assert errors[0][1] is False
    await session.close()
