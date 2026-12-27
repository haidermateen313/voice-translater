"""Real 2-peer WebRTC End-to-End verification test against the live stack.

Verifies:
1. Live health check on Caddy HTTPS (192.168.1.14:8443) and/or FastAPI (127.0.0.1:8000).
2. Real token minting via POST /api/token for a unique room `e2e-verify-<rand>`:
   - `peer-urdu` (`hear_language="ur"`)
   - `peer-english` (`hear_language="en"`)
3. Two real `livekit.rtc.Room` clients connected with `auto_subscribe=False`
   and exact browser isolation (only bot's `to:<my_peer_id>` audio + opposite
   human's VP8 camera video; verifies zero raw-mic or cross-peer subscriptions).
4. Bidirectional REAL spoken audio:
   - EN -> UR: Windows SAPI (`Microsoft David Desktop`) synthesizes English speech;
     `peer-urdu` verifies audible Urdu PCM on `to:peer-urdu` + `lk.translation` caption.
   - UR -> EN: Real spoken Urdu PCM received on `to:peer-urdu` is resampled
     24 kHz -> 16 kHz (or loaded via `--urdu-wav`) and sent back through `peer-urdu`'s
     mic; `peer-english` verifies audible English PCM on `to:peer-english` + caption.
5. Bidirectional synthetic VP8 video (320x240 I420 moving color bars, `simulcast=False`);
   both peers confirm decoded remote video frames with non-zero pixel variance.
6. Clean teardown: streams/sources closed, rooms disconnected, `active_rooms` returns
   to baseline and room state is empty.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import secrets
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from livekit import rtc

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.audio_pipeline import int16_pcm_rms, resample_pcm_int16

DEFAULT_HTTPS_URL = "https://192.168.1.14:8443"
DEFAULT_HTTP_URL = "http://127.0.0.1:8000"
DEFAULT_LIVEKIT_URL = "ws://127.0.0.1:7880"
DEFAULT_ENGLISH_PHRASE = "Hello friend, how are you doing today?"
ACTIVE_RMS_THRESHOLD = 150.0


def _pcm_stats(pcm_bytes: bytes) -> tuple[float, int]:
    """Return (rms, peak_abs) for little-endian int16 mono PCM."""
    if len(pcm_bytes) < 2:
        return 0.0, 0
    usable = len(pcm_bytes) - (len(pcm_bytes) & 1)
    samples = np.frombuffer(pcm_bytes[:usable], dtype=np.int16).astype(np.float64)
    if samples.size == 0:
        return 0.0, 0
    rms = float(np.sqrt(np.mean(samples * samples)))
    peak = int(np.max(np.abs(samples)))
    return rms, peak


def _read_wav_pcm16_mono(path: Path, target_rate: int = 16000) -> bytes:
    """Read a WAV file and convert/resample it to mono int16 PCM at `target_rate`."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-ac",
                "1",
                "-ar",
                str(target_rate),
                "-f",
                "s16le",
                "pipe:1",
            ],
            capture_output=True,
            check=True,
        )
        return proc.stdout

    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise ValueError(f"Expected 16-bit WAV without ffmpeg, got {sampwidth * 8}-bit")
    if channels > 1:
        arr = np.frombuffer(raw, dtype=np.int16).reshape(-1, channels)
        raw = arr.mean(axis=1).astype(np.int16).tobytes()
    if rate != target_rate:
        raw = resample_pcm_int16(raw, rate, target_rate)
    return raw


def _synthesize_english_sapi_pcm16(phrase: str, out_dir: Path) -> bytes:
    """Generate real spoken English 16 kHz mono int16 PCM using Windows SAPI."""
    wav_path = out_dir / "sapi_english.wav"
    safe_phrase = phrase.replace("'", "''")
    safe_wav = str(wav_path).replace("'", "''")
    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        "$voices = $s.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'en-*' }; "
        "if ($voices) { $david = $voices | Where-Object { $_.VoiceInfo.Name -like '*David*' } | Select-Object -First 1; "
        "if ($david) { $s.SelectVoice($david.VoiceInfo.Name) } else { $s.SelectVoice(($voices | Select-Object -First 1).VoiceInfo.Name) } }; "
        "$s.Rate = 0; $s.Volume = 100; "
        f"$s.SetOutputToWaveFile('{safe_wav}'); "
        f"$s.Speak('{safe_phrase}'); "
        "$s.Dispose()"
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    if not wav_path.is_file() or wav_path.stat().st_size == 0:
        raise RuntimeError("Windows SAPI did not produce a valid WAV file.")
    return _read_wav_pcm16_mono(wav_path, target_rate=16000)


def _normalize_for_mic(pcm_16k: bytes, target_peak: int = 18000) -> bytes:
    """Gently normalize speech PCM so round-tripped audio clears VAD threshold cleanly."""
    rms, peak = _pcm_stats(pcm_16k)
    if peak <= 0 or rms <= 0:
        return pcm_16k
    if peak >= 6000 and rms >= 500.0:
        return pcm_16k
    usable = len(pcm_16k) - (len(pcm_16k) & 1)
    samples = np.frombuffer(pcm_16k[:usable], dtype=np.int16).astype(np.float64)
    gain = min(target_peak / float(peak), 8.0)
    boosted = np.clip(np.round(samples * gain), -32768, 32767).astype(np.int16)
    return boosted.tobytes()


def _trim_active_segment(
    frames_24k: list[bytes], threshold: float = ACTIVE_RMS_THRESHOLD, pad_frames: int = 8
) -> bytes:
    """Trim leading/trailing silence around active speech frames."""
    active_idxs = [i for i, f in enumerate(frames_24k) if int16_pcm_rms(f) >= threshold]
    if not active_idxs:
        return b"".join(frames_24k)
    start = max(0, active_idxs[0] - pad_frames)
    end = min(len(frames_24k), active_idxs[-1] + 1 + pad_frames)
    return b"".join(frames_24k[start:end])


def _make_i420_frame(width: int, height: int, frame_idx: int, seed_offset: int) -> rtc.VideoFrame:
    """Create a synthetic moving color-bar I420 frame with numpy."""
    shift = (frame_idx * 10 + seed_offset) % width
    xs = (np.arange(width, dtype=np.uint16) + shift) % width
    bar_idx = (xs * 4) // width
    # Distinct luminance + chroma bars
    y_palette = np.array([40, 110, 175, 230], dtype=np.uint8)
    u_palette = np.array([200, 90, 150, 60], dtype=np.uint8)
    v_palette = np.array([80, 210, 100, 180], dtype=np.uint8)

    y_row = y_palette[bar_idx]
    y_plane = np.tile(y_row, (height, 1))
    # Moving horizontal pulse band
    band_y = (frame_idx * 6 + seed_offset) % height
    y_plane[band_y : min(height, band_y + 18), :] = np.uint8((frame_idx * 37) % 256)

    half_w = width // 2
    half_h = height // 2
    bar_idx_uv = bar_idx[::2][:half_w]
    u_plane = np.tile(u_palette[bar_idx_uv], (half_h, 1))
    v_plane = np.tile(v_palette[bar_idx_uv], (half_h, 1))

    data = np.concatenate([y_plane.ravel(), u_plane.ravel(), v_plane.ravel()]).tobytes()
    return rtc.VideoFrame(width, height, rtc.VideoBufferType.I420, data)


@dataclass
class DirectionCapture:
    """Accumulates translated audio & captions for a single test window."""

    active: bool = False
    send_start_ts: float = 0.0
    first_audible_ts: float | None = None
    last_audible_ts: float | None = None
    total_bytes: int = 0
    active_bytes: int = 0
    frames: list[bytes] = field(default_factory=list)
    active_frames: list[bytes] = field(default_factory=list)
    captions: list[dict[str, Any]] = field(default_factory=list)
    first_caption_ts: float | None = None

    def reset(self, send_start_ts: float) -> None:
        self.active = True
        self.send_start_ts = send_start_ts
        self.first_audible_ts = None
        self.last_audible_ts = None
        self.total_bytes = 0
        self.active_bytes = 0
        self.frames.clear()
        self.active_frames.clear()
        self.captions.clear()
        self.first_caption_ts = None

    def record_frame(self, pcm_bytes: bytes) -> None:
        if not self.active or not pcm_bytes:
            return
        self.total_bytes += len(pcm_bytes)
        self.frames.append(pcm_bytes)
        rms = int16_pcm_rms(pcm_bytes)
        if rms >= ACTIVE_RMS_THRESHOLD:
            now = time.monotonic()
            if self.first_audible_ts is None:
                self.first_audible_ts = now
            self.last_audible_ts = now
            self.active_bytes += len(pcm_bytes)
            self.active_frames.append(pcm_bytes)

    def record_caption(self, msg: dict[str, Any]) -> None:
        if not self.active:
            return
        if self.first_caption_ts is None and (msg.get("output_text") or msg.get("input_text")):
            self.first_caption_ts = time.monotonic()
        self.captions.append(
            {
                "sender_peer_id": msg.get("sender_peer_id", ""),
                "target_peer_id": msg.get("target_peer_id", ""),
                "target_lang": msg.get("target_lang", ""),
                "input_text": msg.get("input_text", ""),
                "output_text": msg.get("output_text", ""),
            }
        )

    def summary(self) -> dict[str, Any]:
        all_pcm = b"".join(self.frames)
        active_pcm = b"".join(self.active_frames)
        overall_rms, overall_peak = _pcm_stats(all_pcm)
        active_rms, active_peak = _pcm_stats(active_pcm)
        latency_ms = (
            round((self.first_audible_ts - self.send_start_ts) * 1000.0, 1)
            if self.first_audible_ts is not None and self.send_start_ts > 0
            else None
        )
        caption_latency_ms = (
            round((self.first_caption_ts - self.send_start_ts) * 1000.0, 1)
            if self.first_caption_ts is not None and self.send_start_ts > 0
            else None
        )
        output_texts = [c["output_text"] for c in self.captions if c.get("output_text")]
        input_texts = [c["input_text"] for c in self.captions if c.get("input_text")]
        return {
            "bytes_received": self.total_bytes,
            "active_bytes_received": self.active_bytes,
            "active_duration_s": round(self.active_bytes / (24000.0 * 2.0), 3),
            "rms": round(overall_rms, 2),
            "active_rms": round(active_rms, 2),
            "peak": overall_peak,
            "active_peak": active_peak,
            "true_end_to_end_latency_ms": latency_ms,
            "first_caption_latency_ms": caption_latency_ms,
            "captions": list(self.captions),
            "combined_input_text": " ".join(input_texts).strip(),
            "combined_output_text": " ".join(output_texts).strip(),
        }


class E2EPeerClient:
    """Real LiveKit RTC peer implementing exact browser track-isolation rules."""

    def __init__(
        self,
        *,
        peer_id: str,
        other_peer_id: str,
        hear_language: str,
        token: str,
        livekit_url: str,
        bot_identity: str,
        expected_audio_track: str,
    ) -> None:
        self.peer_id = peer_id
        self.other_peer_id = other_peer_id
        self.hear_language = hear_language
        self.token = token
        self.livekit_url = livekit_url
        self.bot_identity = bot_identity
        self.expected_audio_track = expected_audio_track

        self.room = rtc.Room()
        self.audio_source: rtc.AudioSource | None = None
        self.video_source: rtc.VideoSource | None = None
        self.audio_pub: rtc.LocalTrackPublication | None = None
        self.video_pub: rtc.LocalTrackPublication | None = None

        self.bot_audio_subscribed = asyncio.Event()
        self.remote_video_subscribed = asyncio.Event()
        self.capture = DirectionCapture()

        # Isolation telemetry
        self.subscribed_audio_tracks: list[str] = []
        self.subscribed_video_tracks: list[str] = []
        self.raw_human_mic_subs = 0
        self.cross_peer_bot_track_visible = False
        self.cross_peer_bot_pub: rtc.RemoteTrackPublication | None = None
        self.cross_peer_audio_subs = 0
        self.cross_peer_probe_active = False
        self.cross_peer_probe_denied = False
        self.cross_peer_probe_denied_reason = ""
        self.cross_peer_probe_subscribed = False
        self.cross_peer_probe_bytes = 0
        self.unverified_caption_packets = 0
        self.status_alerts: list[dict[str, Any]] = []
        self.errors: list[str] = []

        # Video verification telemetry
        self.video_frames_received = 0
        self.video_width = 0
        self.video_height = 0
        self._first_video_luma: np.ndarray | None = None
        self._last_video_luma: np.ndarray | None = None
        self.video_frame_diff_mean = 0.0

        self._stream_tasks: list[asyncio.Task[None]] = []
        self._video_producer_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._closing = False

    def _register_handlers(self) -> None:
        @self.room.on("track_published")
        def _on_track_published(pub: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant) -> None:
            self._handle_publication(pub, participant)

        @self.room.on("track_subscribed")
        def _on_track_subscribed(
            track: rtc.Track,
            pub: rtc.RemoteTrackPublication,
            participant: rtc.RemoteParticipant,
        ) -> None:
            self._handle_subscribed_track(track, pub, participant)

        @self.room.on("data_received")
        def _on_data_received(packet: rtc.DataPacket) -> None:
            self._handle_data(packet)

        @self.room.on("track_subscription_failed")
        def _on_track_sub_failed(participant: rtc.RemoteParticipant, track_sid: str, error: str) -> None:
            if (
                self.cross_peer_probe_active
                and participant.identity == self.bot_identity
                and self.cross_peer_bot_pub is not None
                and track_sid == self.cross_peer_bot_pub.sid
            ):
                self.cross_peer_probe_denied = True
                self.cross_peer_probe_denied_reason = f"track_subscription_failed:{error}"

        @self.room.on("subscription_permission_changed")
        def _on_sub_perm_changed(
            participant: rtc.RemoteParticipant, track_sid: str, allowed: bool
        ) -> None:
            if (
                participant.identity == self.bot_identity
                and self.cross_peer_bot_pub is not None
                and track_sid == self.cross_peer_bot_pub.sid
                and not allowed
            ):
                self.cross_peer_probe_denied = True
                self.cross_peer_probe_denied_reason = "subscription_permission_changed:allowed=False"

    def _handle_publication(
        self, pub: rtc.RemoteTrackPublication, participant: rtc.RemoteParticipant
    ) -> None:
        ident = participant.identity
        if pub.kind == rtc.TrackKind.KIND_AUDIO:
            if ident == self.bot_identity:
                if pub.name == self.expected_audio_track:
                    pub.set_subscribed(True)
                elif pub.name == f"to:{self.other_peer_id}":
                    # LiveKit signals publication metadata even when SFU blocks subscribing.
                    # Never subscribe during normal call; verified via negative probe before teardown.
                    self.cross_peer_bot_track_visible = True
                    self.cross_peer_bot_pub = pub
            else:
                # Never subscribe to raw remote human microphone audio.
                return
        elif pub.kind == rtc.TrackKind.KIND_VIDEO:
            if ident != self.bot_identity and ident != self.peer_id:
                pub.set_subscribed(True)

    def _handle_subscribed_track(
        self,
        track: rtc.Track,
        pub: rtc.RemoteTrackPublication,
        participant: rtc.RemoteParticipant,
    ) -> None:
        ident = participant.identity
        label = f"{ident}:{pub.name}"
        if pub.kind == rtc.TrackKind.KIND_AUDIO:
            self.subscribed_audio_tracks.append(label)
            if ident != self.bot_identity:
                self.raw_human_mic_subs += 1
                self.errors.append(f"ISOLATION_VIOLATION: subscribed to raw human mic {label}")
                return
            if pub.name != self.expected_audio_track:
                if self.cross_peer_probe_active and pub.name == f"to:{self.other_peer_id}":
                    self.cross_peer_probe_subscribed = True
                self.cross_peer_audio_subs += 1
                self.errors.append(f"ISOLATION_VIOLATION: subscribed to unexpected bot track {label}")
                return
            self.bot_audio_subscribed.set()
            task = asyncio.create_task(self._read_audio_stream(track), name=f"rx-audio-{self.peer_id}")
            self._stream_tasks.append(task)
        elif pub.kind == rtc.TrackKind.KIND_VIDEO:
            self.subscribed_video_tracks.append(label)
            if ident != self.bot_identity and ident != self.peer_id:
                self.remote_video_subscribed.set()
                task = asyncio.create_task(self._read_video_stream(track), name=f"rx-video-{self.peer_id}")
                self._stream_tasks.append(task)

    def _handle_data(self, packet: rtc.DataPacket) -> None:
        topic = packet.topic or ""
        sender = packet.participant.identity if packet.participant else ""
        try:
            msg = json.loads(bytes(packet.data).decode("utf-8"))
        except Exception:
            return
        if not isinstance(msg, dict):
            return
        if topic == "lk.translation":
            if sender != self.bot_identity:
                self.unverified_caption_packets += 1
                return
            if msg.get("target_peer_id") and msg["target_peer_id"] != self.peer_id:
                return
            self.capture.record_caption(msg)
        elif topic == "lk.status":
            if sender == self.bot_identity:
                self.status_alerts.append(msg)

    async def _read_audio_stream(self, track: rtc.Track) -> None:
        stream = rtc.AudioStream(track, sample_rate=24000, num_channels=1, frame_size_ms=20)
        try:
            async for event in stream:
                if self._closing:
                    break
                pcm_bytes = bytes(event.frame.data)
                if pcm_bytes:
                    self.capture.record_frame(pcm_bytes)
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self.errors.append(f"audio_stream_error[{self.peer_id}]: {exc}")
        finally:
            try:
                await stream.aclose()
            except Exception:
                pass

    async def _read_video_stream(self, track: rtc.Track) -> None:
        stream = rtc.VideoStream(track, format=rtc.VideoBufferType.I420)
        try:
            async for event in stream:
                if self._closing:
                    break
                frame = event.frame
                self.video_frames_received += 1
                self.video_width = frame.width
                self.video_height = frame.height
                y_size = frame.width * frame.height
                raw = bytes(frame.data)
                if len(raw) >= y_size:
                    y_plane = np.frombuffer(raw[:y_size], dtype=np.uint8).astype(np.float32)
                    if self._first_video_luma is None:
                        self._first_video_luma = y_plane
                    else:
                        self._last_video_luma = y_plane
                        if self._first_video_luma.shape == y_plane.shape:
                            diff = float(np.mean(np.abs(y_plane - self._first_video_luma)))
                            if diff > self.video_frame_diff_mean:
                                self.video_frame_diff_mean = diff
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self.errors.append(f"video_stream_error[{self.peer_id}]: {exc}")
        finally:
            try:
                await stream.aclose()
            except Exception:
                pass

    async def connect(self) -> None:
        self._register_handlers()
        options = rtc.RoomOptions(auto_subscribe=False, single_peer_connection=False)
        await self.room.connect(self.livekit_url, self.token, options=options)
        for participant in list(self.room.remote_participants.values()):
            for pub in list(participant.track_publications.values()):
                self._handle_publication(pub, participant)
                if pub.subscribed and pub.track is not None:
                    self._handle_subscribed_track(pub.track, pub, participant)

    async def publish_media(self, seed_offset: int) -> None:
        # 1. Audio track (16 kHz mono mic source)
        self.audio_source = rtc.AudioSource(sample_rate=16000, num_channels=1, queue_size_ms=500)
        audio_track = rtc.LocalAudioTrack.create_audio_track("mic", self.audio_source)
        audio_opts = rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE)
        self.audio_pub = await self.room.local_participant.publish_track(audio_track, audio_opts)

        # 2. Synthetic VP8 camera track (320x240 I420, single-layer)
        self.video_source = rtc.VideoSource(width=320, height=240)
        video_track = rtc.LocalVideoTrack.create_video_track("cam", self.video_source)
        video_opts = rtc.TrackPublishOptions(
            source=rtc.TrackSource.SOURCE_CAMERA,
            video_codec=rtc.VideoCodec.VP8,
            simulcast=False,
            video_encoding=rtc.VideoEncoding(max_bitrate=400_000, max_framerate=15),
        )
        self.video_pub = await self.room.local_participant.publish_track(video_track, video_opts)
        self._video_producer_task = asyncio.create_task(
            self._produce_video(seed_offset), name=f"tx-video-{self.peer_id}"
        )

    async def _produce_video(self, seed_offset: int) -> None:
        assert self.video_source is not None
        frame_idx = 0
        interval_s = 1.0 / 15.0
        next_deadline = time.monotonic()
        try:
            while not self._stop_event.is_set() and not self._closing:
                frame = _make_i420_frame(320, 240, frame_idx, seed_offset)
                ts_us = int(time.monotonic() * 1_000_000)
                res = self.video_source.capture_frame(frame, timestamp_us=ts_us)
                if asyncio.iscoroutine(res):
                    await res
                frame_idx += 1
                next_deadline += interval_s
                delay = next_deadline - time.monotonic()
                if delay > 0.001:
                    await asyncio.sleep(delay)
                elif delay < -0.2:
                    next_deadline = time.monotonic()
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            self.errors.append(f"video_producer_error[{self.peer_id}]: {exc}")

    async def send_speech_pcm16(self, pcm_16k: bytes, trailing_silence_s: float = 1.0) -> None:
        """Stream 16 kHz mono int16 PCM in real-time 20ms frames."""
        assert self.audio_source is not None
        frame_samples = 320  # 20ms @ 16kHz
        frame_bytes = frame_samples * 2
        usable = len(pcm_16k) - (len(pcm_16k) & 1)
        tail = bytes(int(round(trailing_silence_s * 16000)) * 2)
        payload = pcm_16k[:usable] + tail
        rem = len(payload) % frame_bytes
        if rem:
            payload += bytes(frame_bytes - rem)

        next_deadline = time.monotonic()
        for offset in range(0, len(payload), frame_bytes):
            chunk = payload[offset : offset + frame_bytes]
            frame = rtc.AudioFrame(
                data=chunk,
                sample_rate=16000,
                num_channels=1,
                samples_per_channel=frame_samples,
            )
            await self.audio_source.capture_frame(frame)
            next_deadline += 0.02
            delay = next_deadline - time.monotonic()
            if delay > 0.001:
                await asyncio.sleep(delay)
            elif delay < -0.1:
                next_deadline = time.monotonic()

    async def close(self) -> None:
        self._closing = True
        self._stop_event.set()

        tasks = list(self._stream_tasks)
        if self._video_producer_task is not None:
            tasks.append(self._video_producer_task)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._stream_tasks.clear()

        if self.video_source is not None:
            try:
                await self.video_source.aclose()
            except Exception:
                pass
            self.video_source = None

        if self.audio_source is not None:
            try:
                await self.audio_source.aclose()
            except Exception:
                pass
            self.audio_source = None

        try:
            await self.room.disconnect()
        except Exception:
            pass

    async def probe_cross_peer_blocked(self, wait_s: float = 1.5) -> dict[str, Any]:
        """Attempt subscribing to the opposite peer's `to:<other>` track and confirm SFU denies it."""
        if self.cross_peer_bot_pub is None:
            return {"probed": False, "blocked": True, "reason": "track_not_visible"}
        self.cross_peer_probe_active = True
        try:
            self.cross_peer_bot_pub.set_subscribed(True)
        except Exception as exc:
            self.cross_peer_probe_denied = True
            self.cross_peer_probe_denied_reason = f"exception:{type(exc).__name__}:{exc}"
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            if self.cross_peer_probe_subscribed or self.cross_peer_probe_denied:
                break
            await asyncio.sleep(0.1)
        # Ensure we reset subscription intent back to False cleanly.
        try:
            self.cross_peer_bot_pub.set_subscribed(False)
        except Exception:
            pass
        blocked = (not self.cross_peer_probe_subscribed) and (not self.cross_peer_bot_pub.subscribed)
        return {
            "probed": True,
            "blocked": blocked,
            "denied_event": self.cross_peer_probe_denied,
            "reason": self.cross_peer_probe_denied_reason or ("blocked_no_sub" if blocked else "SUBSCRIBED"),
            "subscribed": self.cross_peer_probe_subscribed or bool(self.cross_peer_bot_pub.subscribed),
        }

    def isolation_summary(self) -> dict[str, Any]:
        return {
            "expected_audio_track": self.expected_audio_track,
            "subscribed_audio_tracks": self.subscribed_audio_tracks,
            "subscribed_video_tracks": self.subscribed_video_tracks,
            "raw_human_mic_subs": self.raw_human_mic_subs,
            "cross_peer_bot_track_visible": self.cross_peer_bot_track_visible,
            "cross_peer_audio_subs": self.cross_peer_audio_subs,
            "unverified_caption_packets": self.unverified_caption_packets,
        }

    def video_summary(self) -> dict[str, Any]:
        return {
            "frames_received": self.video_frames_received,
            "width": self.video_width,
            "height": self.video_height,
            "frame_diff_mean": round(self.video_frame_diff_mean, 2),
        }


async def _wait_for_translation(
    receiver: E2EPeerClient,
    *,
    timeout_s: float,
    min_active_bytes: int = 12000,
    quiet_after_speech_s: float = 1.6,
) -> None:
    """Wait until audible translated speech + caption arrive and utterance settles."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        cap = receiver.capture
        has_audio = cap.active_bytes >= min_active_bytes
        has_caption = any(bool(c.get("output_text")) for c in cap.captions)
        quiet_done = (
            cap.last_audible_ts is not None
            and (time.monotonic() - cap.last_audible_ts) >= quiet_after_speech_s
        )
        if has_audio and has_caption and quiet_done:
            return
        # Abort early on non-recoverable status alerts (429 / 1007).
        for alert in receiver.status_alerts:
            if alert.get("code") in {"rate_limit_429", "invalid_config_1007"}:
                return
        await asyncio.sleep(0.15)


async def _check_health(client: httpx.AsyncClient, url: str) -> dict[str, Any]:
    try:
        resp = await client.get(f"{url.rstrip('/')}/api/health", timeout=5.0)
        return {"url": url, "ok": resp.status_code == 200, "status_code": resp.status_code, "body": resp.json()}
    except Exception as exc:
        return {"url": url, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


async def run_e2e(args: argparse.Namespace) -> dict[str, Any]:
    room_id = f"e2e-verify-{secrets.token_hex(4)}"
    headers = {"Content-Type": "application/json"}
    if args.access_code:
        headers["X-Access-Code"] = args.access_code

    report: dict[str, Any] = {
        "room_id": room_id,
        "livekit_url": args.livekit_url,
        "checks": {},
        "health": {},
        "errors": [],
    }

    peer_urdu: E2EPeerClient | None = None
    peer_english: E2EPeerClient | None = None
    baseline_active_rooms: int | None = None
    api_base_url = args.base_url

    async with httpx.AsyncClient(verify=args.verify_tls, timeout=15.0) as http:
        https_health = await _check_health(http, DEFAULT_HTTPS_URL)
        http_health = await _check_health(http, DEFAULT_HTTP_URL)
        report["health"] = {"https_8443": https_health, "http_8000": http_health}

        if api_base_url == DEFAULT_HTTPS_URL and not https_health.get("ok") and http_health.get("ok"):
            api_base_url = DEFAULT_HTTP_URL
        report["api_base_url"] = api_base_url

        active_health = https_health if api_base_url == DEFAULT_HTTPS_URL else http_health
        if not active_health.get("ok"):
            report["errors"].append(f"Health check failed for {api_base_url}: {active_health}")
            report["passed"] = False
            return report

        baseline_active_rooms = int(active_health["body"].get("active_rooms", 0))
        report["baseline_active_rooms"] = baseline_active_rooms
        report["checks"]["health_https_8443"] = bool(https_health.get("ok"))
        report["checks"]["health_http_8000"] = bool(http_health.get("ok"))

        # Mint real tokens for both peers
        urdu_tok_resp = await http.post(
            f"{api_base_url.rstrip('/')}/api/token",
            headers=headers,
            json={
                "room_id": room_id,
                "peer_id": "peer-urdu",
                "display_name": "Peer Urdu",
                "hear_language": "ur",
                "voice": "auto",
                "profile_id": "default_client_call",
            },
        )
        urdu_tok_resp.raise_for_status()
        urdu_tok = urdu_tok_resp.json()

        en_tok_resp = await http.post(
            f"{api_base_url.rstrip('/')}/api/token",
            headers=headers,
            json={
                "room_id": room_id,
                "peer_id": "peer-english",
                "display_name": "Peer English",
                "hear_language": "en",
                "voice": "auto",
                "profile_id": "default_client_call",
            },
        )
        en_tok_resp.raise_for_status()
        en_tok = en_tok_resp.json()

        report["tokens"] = {
            "peer_urdu_bot_status": urdu_tok.get("bot_status"),
            "peer_english_bot_status": en_tok.get("bot_status"),
            "expected_tracks": [
                urdu_tok.get("expected_audio_track"),
                en_tok.get("expected_audio_track"),
            ],
            "duplex_mode": en_tok.get("duplex_mode"),
            "public_livekit_url": en_tok.get("livekit_url"),
        }

        bot_identity = urdu_tok.get("bot_identity", "translator-bot")
        peer_urdu = E2EPeerClient(
            peer_id="peer-urdu",
            other_peer_id="peer-english",
            hear_language="ur",
            token=urdu_tok["token"],
            livekit_url=args.livekit_url,
            bot_identity=bot_identity,
            expected_audio_track=urdu_tok["expected_audio_track"],
        )
        peer_english = E2EPeerClient(
            peer_id="peer-english",
            other_peer_id="peer-urdu",
            hear_language="en",
            token=en_tok["token"],
            livekit_url=args.livekit_url,
            bot_identity=bot_identity,
            expected_audio_track=en_tok["expected_audio_track"],
        )

        try:
            # Connect both peers with strict auto_subscribe=False
            await asyncio.gather(peer_urdu.connect(), peer_english.connect())
            await asyncio.gather(peer_urdu.publish_media(seed_offset=10), peer_english.publish_media(seed_offset=120))

            # Wait for bot outbound audio tracks & cross-peer VP8 video subscriptions
            await asyncio.wait_for(
                asyncio.gather(
                    peer_urdu.bot_audio_subscribed.wait(),
                    peer_english.bot_audio_subscribed.wait(),
                    peer_urdu.remote_video_subscribed.wait(),
                    peer_english.remote_video_subscribed.wait(),
                ),
                timeout=12.0,
            )

            # Give prewarm + video decoder ~2.0s to settle
            await asyncio.sleep(2.0)

            with tempfile.TemporaryDirectory(prefix="e2e-voice-") as tmp_dir:
                tmp_path = Path(tmp_dir)
                if args.english_wav:
                    en_pcm_16k = _read_wav_pcm16_mono(Path(args.english_wav), target_rate=16000)
                    en_source = f"wav:{args.english_wav}"
                else:
                    en_pcm_16k = _synthesize_english_sapi_pcm16(args.english_phrase, tmp_path)
                    en_source = "sapi:Microsoft David Desktop"
                en_rms, en_peak = _pcm_stats(en_pcm_16k)

                # --- Direction 1: EN -> UR ---
                peer_urdu.capture.reset(time.monotonic())
                peer_english.capture.reset(time.monotonic())
                send_task = asyncio.create_task(peer_english.send_speech_pcm16(en_pcm_16k, trailing_silence_s=1.0))
                wait_task = asyncio.create_task(
                    _wait_for_translation(peer_urdu, timeout_s=args.listen_timeout)
                )
                await send_task
                await wait_task

                en_to_ur = peer_urdu.capture.summary()
                en_to_ur["input_source"] = en_source
                en_to_ur["input_phrase"] = args.english_phrase
                en_to_ur["input_duration_s"] = round(len(en_pcm_16k) / (16000.0 * 2.0), 3)
                en_to_ur["input_rms"] = round(en_rms, 2)
                en_to_ur["input_peak"] = en_peak
                en_to_ur["sender_echo_active_bytes"] = peer_english.capture.active_bytes
                report["en_to_ur"] = en_to_ur

                # Brief gap between directions
                await asyncio.sleep(1.5)

                # --- Direction 2: UR -> EN ---
                if args.urdu_wav:
                    ur_pcm_16k = _read_wav_pcm16_mono(Path(args.urdu_wav), target_rate=16000)
                    ur_source = f"wav:{args.urdu_wav}"
                else:
                    raw_ur_24k = _trim_active_segment(peer_urdu.capture.frames)
                    ur_pcm_16k = _normalize_for_mic(resample_pcm_int16(raw_ur_24k, 24000, 16000))
                    ur_source = "roundtrip:to:peer-urdu(24k->16k)"

                ur_rms, ur_peak = _pcm_stats(ur_pcm_16k)
                if len(ur_pcm_16k) >= 6400 and ur_rms >= ACTIVE_RMS_THRESHOLD:
                    peer_english.capture.reset(time.monotonic())
                    peer_urdu.capture.reset(time.monotonic())
                    send_task = asyncio.create_task(peer_urdu.send_speech_pcm16(ur_pcm_16k, trailing_silence_s=1.0))
                    wait_task = asyncio.create_task(
                        _wait_for_translation(peer_english, timeout_s=args.listen_timeout)
                    )
                    await send_task
                    await wait_task
                    ur_to_en = peer_english.capture.summary()
                    ur_to_en["sender_echo_active_bytes"] = peer_urdu.capture.active_bytes
                else:
                    ur_to_en = {
                        "bytes_received": 0,
                        "active_bytes_received": 0,
                        "rms": 0.0,
                        "active_rms": 0.0,
                        "true_end_to_end_latency_ms": None,
                        "captions": [],
                        "combined_output_text": "",
                        "skipped_reason": "No audible Urdu audio available to round-trip from EN->UR step.",
                    }
                ur_to_en["input_source"] = ur_source
                ur_to_en["input_duration_s"] = round(len(ur_pcm_16k) / (16000.0 * 2.0), 3)
                ur_to_en["input_rms"] = round(ur_rms, 2)
                ur_to_en["input_peak"] = ur_peak
                report["ur_to_en"] = ur_to_en

            # Capture connected room state snapshot before negative isolation probe & teardown
            state_resp = await http.get(
                f"{api_base_url.rstrip('/')}/api/room/{room_id}/state",
                headers=headers,
            )
            report["connected_room_state"] = state_resp.json() if state_resp.status_code == 200 else {"status": state_resp.status_code}

            # Video verification
            report["video"] = {
                "peer_urdu_rx": peer_urdu.video_summary(),
                "peer_english_rx": peer_english.video_summary(),
            }

            # Negative SFU permission probe: verify neither peer can subscribe to `to:<other>`
            ur_probe, en_probe = await asyncio.gather(
                peer_urdu.probe_cross_peer_blocked(wait_s=1.5),
                peer_english.probe_cross_peer_blocked(wait_s=1.5),
            )
            iso_ur_sum = peer_urdu.isolation_summary()
            iso_ur_sum["sfu_negative_probe"] = ur_probe
            iso_en_sum = peer_english.isolation_summary()
            iso_en_sum["sfu_negative_probe"] = en_probe
            report["isolation"] = {
                "peer_urdu": iso_ur_sum,
                "peer_english": iso_en_sum,
            }
            report["status_alerts"] = {
                "peer_urdu": peer_urdu.status_alerts,
                "peer_english": peer_english.status_alerts,
            }
            report["errors"].extend(peer_urdu.errors)
            report["errors"].extend(peer_english.errors)
        finally:
            await asyncio.gather(
                peer_urdu.close(),
                peer_english.close(),
                return_exceptions=True,
            )

        # Verify clean teardown (active_rooms back to baseline & room empty)
        teardown_ok = False
        final_active_rooms: int | None = None
        final_room_state: dict[str, Any] = {}
        teardown_deadline = time.monotonic() + 6.0
        while time.monotonic() < teardown_deadline:
            h_res = await _check_health(http, api_base_url)
            s_res = await http.get(
                f"{api_base_url.rstrip('/')}/api/room/{room_id}/state",
                headers=headers,
            )
            if h_res.get("ok"):
                final_active_rooms = int(h_res["body"].get("active_rooms", -1))
            if s_res.status_code == 200:
                final_room_state = s_res.json()
            if (
                final_active_rooms is not None
                and baseline_active_rooms is not None
                and final_active_rooms <= baseline_active_rooms
                and not final_room_state.get("peers")
                and not final_room_state.get("active_sessions")
            ):
                teardown_ok = True
                break
            await asyncio.sleep(0.3)

        report["clean_teardown"] = {
            "ok": teardown_ok,
            "baseline_active_rooms": baseline_active_rooms,
            "final_active_rooms": final_active_rooms,
            "final_peers": list(final_room_state.get("peers", {}).keys()),
            "final_active_sessions": final_room_state.get("active_sessions", []),
        }

    # Evaluate strict pass/fail checks
    en_ur = report.get("en_to_ur", {})
    ur_en = report.get("ur_to_en", {})
    vid_ur = report.get("video", {}).get("peer_urdu_rx", {})
    vid_en = report.get("video", {}).get("peer_english_rx", {})
    iso_ur = report.get("isolation", {}).get("peer_urdu", {})
    iso_en = report.get("isolation", {}).get("peer_english", {})

    checks = report["checks"]
    checks["isolation_ok"] = (
        iso_ur.get("raw_human_mic_subs", 1) == 0
        and iso_en.get("raw_human_mic_subs", 1) == 0
        and iso_ur.get("cross_peer_audio_subs", 1) == 0
        and iso_en.get("cross_peer_audio_subs", 1) == 0
        and bool(iso_ur.get("sfu_negative_probe", {}).get("blocked"))
        and bool(iso_en.get("sfu_negative_probe", {}).get("blocked"))
        and iso_ur.get("unverified_caption_packets", 1) == 0
        and iso_en.get("unverified_caption_packets", 1) == 0
    )
    checks["en_to_ur_audio_ok"] = (
        en_ur.get("active_bytes_received", 0) > 0 and en_ur.get("active_rms", 0.0) >= ACTIVE_RMS_THRESHOLD
    )
    checks["en_to_ur_caption_ok"] = bool(en_ur.get("combined_output_text"))
    checks["ur_to_en_audio_ok"] = (
        ur_en.get("active_bytes_received", 0) > 0 and ur_en.get("active_rms", 0.0) >= ACTIVE_RMS_THRESHOLD
    )
    checks["ur_to_en_caption_ok"] = bool(ur_en.get("combined_output_text"))
    checks["video_bidirectional_ok"] = (
        vid_ur.get("frames_received", 0) > 0
        and vid_ur.get("frame_diff_mean", 0.0) > 0.0
        and vid_en.get("frames_received", 0) > 0
        and vid_en.get("frame_diff_mean", 0.0) > 0.0
    )
    checks["clean_teardown_ok"] = bool(report.get("clean_teardown", {}).get("ok"))
    checks["no_errors"] = len(report["errors"]) == 0

    report["passed"] = all(
        [
            checks.get("health_https_8443") or checks.get("health_http_8000"),
            checks["isolation_ok"],
            checks["en_to_ur_audio_ok"],
            checks["en_to_ur_caption_ok"],
            checks["ur_to_en_audio_ok"],
            checks["ur_to_en_caption_ok"],
            checks["video_bidirectional_ok"],
            checks["clean_teardown_ok"],
            checks["no_errors"],
        ]
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Real 2-peer WebRTC E2E verification test")
    parser.add_argument("--base-url", default=DEFAULT_HTTPS_URL)
    parser.add_argument("--livekit-url", default=DEFAULT_LIVEKIT_URL)
    parser.add_argument("--access-code", default="")
    parser.add_argument("--verify-tls", action="store_true")
    parser.add_argument("--english-phrase", default=DEFAULT_ENGLISH_PHRASE)
    parser.add_argument("--english-wav", default="")
    parser.add_argument("--urdu-wav", default="")
    parser.add_argument("--listen-timeout", type=float, default=18.0)
    args = parser.parse_args()

    try:
        report = asyncio.run(run_e2e(args))
    except Exception as exc:
        report = {
            "passed": False,
            "errors": [f"{type(exc).__name__}: {exc}"],
        }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
