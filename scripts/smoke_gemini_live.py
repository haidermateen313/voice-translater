"""Phase 0 smoke test for Gemini Live Translate (`gemini-4-live-translate`).

Supports:
  --dry-run           Validate LiveConnectConfig builder & SDK fields without an API key.
  --test-concurrency  Check whether 2 simultaneous sessions are accepted (Free vs Paid Tier).
  --test-echo-target  Compare echo_target_language=False vs True.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from google import genai
from google.genai import types

from backend.config import get_settings
from backend.profile_store import ProfileStore
from backend.translator_session import build_live_connect_config, is_rate_limit_error


def _make_sine_pcm16(freq_hz: float = 440.0, duration_s: float = 0.25, rate: int = 16000) -> bytes:
    total = int(rate * duration_s)
    samples = [
        int(max(-32768, min(32767, round(8000 * math.sin(2.0 * math.pi * freq_hz * i / rate)))))
        for i in range(total)
    ]
    return struct.pack(f"<{total}h", *samples)


def run_dry_run() -> int:
    """Validate config builder fields and SDK schema without touching the network."""
    settings = get_settings()
    store = ProfileStore(ROOT / settings.profiles_dir)
    prompt = store.build_system_instruction("default_client_call", "en")

    checks: list[tuple[str, bool, str]] = []

    try:
        cfg = build_live_connect_config(
            target_lang="en",
            echo_target_language=settings.echo_target_language,
            voice_name="auto",
            system_instruction=prompt,
            enable_transcriptions=True,
        )
        checks.append(("response_modalities==['AUDIO']", list(cfg.response_modalities or []) == ["AUDIO"], str(cfg.response_modalities)))
        checks.append(("translation_config", cfg.translation_config is not None, str(cfg.translation_config)))
        checks.append(("speech_config_omitted_for_auto", cfg.speech_config is None, str(cfg.speech_config)))
        checks.append(("system_instruction", bool(cfg.system_instruction), f"{len(prompt)} chars"))
        checks.append(("input_audio_transcription", cfg.input_audio_transcription is not None, "configured"))
        checks.append(("output_audio_transcription", cfg.output_audio_transcription is not None, "configured"))
    except Exception as exc:
        checks.append(("build_live_connect_config(auto)", False, f"{type(exc).__name__}: {exc}"))

    try:
        cfg_voice = build_live_connect_config(
            target_lang="ur",
            echo_target_language=True,
            voice_name="Puck",
            system_instruction=prompt,
        )
        has_prebuilt = (
            cfg_voice.speech_config is not None
            and cfg_voice.speech_config.voice_config is not None
            and cfg_voice.speech_config.voice_config.prebuilt_voice_config is not None
            and cfg_voice.speech_config.voice_config.prebuilt_voice_config.voice_name == "Puck"
        )
        checks.append(("prebuilt_voice_config(Puck)", has_prebuilt, str(cfg_voice.speech_config)))
    except Exception as exc:
        checks.append(("prebuilt_voice_config(Puck)", False, f"{type(exc).__name__}: {exc}"))

    try:
        build_live_connect_config(target_lang="en", voice_name="voice_123")
        checks.append(("reject_forbidden_voice_prefix", False, "did not raise ValueError"))
    except ValueError:
        checks.append(("reject_forbidden_voice_prefix", True, "raised ValueError as expected"))

    try:
        build_live_connect_config(target_lang="auto")
        checks.append(("reject_auto_target_lang", False, "did not raise ValueError"))
    except ValueError:
        checks.append(("reject_auto_target_lang", True, "raised ValueError as expected"))

    has_realtime_cfg = hasattr(types, "RealtimeInputConfig")
    checks.append(("sdk_has_RealtimeInputConfig", has_realtime_cfg, "present" if has_realtime_cfg else "missing"))
    checks.append(("sdk_has_TranslationConfig", hasattr(types, "TranslationConfig"), "present" if hasattr(types, "TranslationConfig") else "missing"))

    print("=== Gemini Live Smoke Test (DRY RUN) ===")
    all_ok = True
    for name, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}: {detail}")
        if not passed:
            all_ok = False
    return 0 if all_ok else 1


async def _probe_single_session(
    client: genai.Client,
    model: str,
    target_lang: str,
    echo_target: bool,
    voice_name: str | None,
    system_instruction: str,
    label: str,
) -> tuple[bool, str]:
    cfg = build_live_connect_config(
        target_lang=target_lang,
        echo_target_language=echo_target,
        voice_name=voice_name,
        system_instruction=system_instruction,
        enable_transcriptions=True,
    )
    try:
        async with client.aio.live.connect(model=model, config=cfg) as ws:
            pcm = _make_sine_pcm16()
            await ws.send_realtime_input(
                audio=types.Blob(data=pcm, mime_type="audio/pcm;rate=16000")
            )
            return True, f"{label}: connected & sent 250ms PCM"
    except Exception as exc:
        tag = "429/rate-limit" if is_rate_limit_error(exc) else type(exc).__name__
        return False, f"{label}: {tag} -> {exc}"


async def run_live(test_concurrency: bool, test_echo_target: bool) -> int:
    settings = get_settings()
    if not settings.gemini_api_key:
        print("[FAIL] GEMINI_API_KEY is empty. Add it to .env or run with --dry-run.")
        return 2

    store = ProfileStore(ROOT / settings.profiles_dir)
    prompt = store.build_system_instruction("default_client_call", "en")
    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options={"api_version": "v1beta"},
    )

    print(f"=== Gemini Live Smoke Test (LIVE: model={settings.gemini_model}) ===")
    ok, msg = await _probe_single_session(
        client,
        settings.gemini_model,
        target_lang="en",
        echo_target=settings.echo_target_language,
        voice_name="auto",
        system_instruction=prompt,
        label="base_auto_voice",
    )
    print(f"[{'PASS' if ok else 'FAIL'}] {msg}")
    all_ok = ok

    if test_echo_target:
        for val in (False, True):
            e_ok, e_msg = await _probe_single_session(
                client,
                settings.gemini_model,
                target_lang="en",
                echo_target=val,
                voice_name="auto",
                system_instruction=prompt,
                label=f"echo_target_language={val}",
            )
            print(f"[{'PASS' if e_ok else 'FAIL'}] {e_msg}")
            all_ok = all_ok and e_ok

    if test_concurrency:
        cfg_a = build_live_connect_config(
            target_lang="en",
            echo_target_language=settings.echo_target_language,
            voice_name="auto",
            system_instruction=prompt,
        )
        cfg_b = build_live_connect_config(
            target_lang="ur",
            echo_target_language=settings.echo_target_language,
            voice_name="auto",
            system_instruction=store.build_system_instruction("default_client_call", "ur"),
        )
        try:
            async with (
                client.aio.live.connect(model=settings.gemini_model, config=cfg_a) as ws_a,
                client.aio.live.connect(model=settings.gemini_model, config=cfg_b) as ws_b,
            ):
                pcm = _make_sine_pcm16()
                await asyncio.gather(
                    ws_a.send_realtime_input(audio=types.Blob(data=pcm, mime_type="audio/pcm;rate=16000")),
                    ws_b.send_realtime_input(audio=types.Blob(data=pcm, mime_type="audio/pcm;rate=16000")),
                )
                print("[PASS] concurrency=2 accepted (safe for full_duplex / blue_green)")
        except Exception as exc:
            kind = "429/concurrency=1" if is_rate_limit_error(exc) else type(exc).__name__
            print(f"[WARN] concurrency=2 rejected ({kind}: {exc}) -> keep DUPLEX_MODE=half_duplex & SWAP_MODE=hard_swap")

    return 0 if all_ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 0 smoke test for Gemini Live Translate")
    parser.add_argument("--dry-run", action="store_true", help="Validate config without API key")
    parser.add_argument("--test-concurrency", action="store_true", help="Test 2 concurrent live sessions")
    parser.add_argument("--test-echo-target", action="store_true", help="Test echo_target_language False vs True")
    args = parser.parse_args()

    if args.dry_run:
        return run_dry_run()
    return asyncio.run(run_live(args.test_concurrency, args.test_echo_target))


if __name__ == "__main__":
    raise SystemExit(main())
