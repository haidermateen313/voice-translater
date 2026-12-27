"""Offline/mock loopback audio benchmark measuring chunking, ring buffer, RMS, ducking, TTFA, RTF."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import struct
import sys
import time
import wave
from collections.abc import AsyncIterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.audio_pipeline import (
    BoundedAudioRingBuffer,
    PcmFrameChunker,
    int16_pcm_rms,
    mix_ducked_pcm,
    resample_pcm_int16,
)
from backend.config import Settings
from backend.profile_store import ProfileStore
from backend.room_manager import PeerConfig, RoomManager
from backend.telemetry import TelemetryStore
from backend.translator_session import TranslationOutput


def _generate_synthetic_speech_wav(path: Path, duration_s: float = 2.0, sample_rate: int = 16000) -> bytes:
    """Create a deterministic modulated tone simulating speech bursts + short pauses."""
    total_samples = int(duration_s * sample_rate)
    samples = []
    for i in range(total_samples):
        t = i / sample_rate
        # Alternate 400ms speech bursts and 100ms pauses
        phase = t % 0.5
        env = 1.0 if phase < 0.4 else 0.02
        amp = 9000.0 * env * (0.65 + 0.35 * math.sin(2.0 * math.pi * 3.5 * t))
        val = amp * (
            0.7 * math.sin(2.0 * math.pi * 220.0 * t)
            + 0.3 * math.sin(2.0 * math.pi * 440.0 * t)
        )
        samples.append(int(max(-32768, min(32767, round(val)))))
    pcm = struct.pack(f"<{total_samples}h", *samples)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return pcm


class _MockBenchmarkDriver:
    """Deterministic mock Gemini Live driver converting 16k PCM into 24k PCM with simulated latency."""

    def __init__(self, simulated_delay_s: float = 0.004) -> None:
        self._delay_s = simulated_delay_s
        self._queue: asyncio.Queue[TranslationOutput | None] = asyncio.Queue()
        self._closed = False

    async def connect(self, *, model: str, config: object) -> None:
        self._closed = False

    async def send_audio(self, pcm_16k: bytes) -> None:
        if self._closed:
            return
        if self._delay_s > 0:
            await asyncio.sleep(self._delay_s)
        pcm_24k = resample_pcm_int16(pcm_16k, 16000, 24000)
        await self._queue.put(
            TranslationOutput(
                audio_24k=pcm_24k,
                input_transcript="میٹنگ کا مائل اسٹون کب ہے؟",
                output_transcript="When is the meeting milestone?",
            )
        )

    async def receive(self) -> AsyncIterator[TranslationOutput]:
        while not self._closed:
            item = await self._queue.get()
            if item is None:
                break
            yield item

    async def close(self) -> None:
        self._closed = True
        await self._queue.put(None)


async def run_mock_benchmark(logs_dir: Path, duration_s: float) -> dict:
    logs_dir.mkdir(parents=True, exist_ok=True)
    wav_path = logs_dir / "synthetic_ur_en_sample.wav"
    pcm_16k = _generate_synthetic_speech_wav(wav_path, duration_s=duration_s, sample_rate=16000)

    settings = Settings(
        duplex_mode="half_duplex",
        swap_mode="hard_swap",
        logs_dir=str(logs_dir),
        profiles_dir=str(ROOT / "profiles"),
        prebuffer_ms=60,
        max_buffer_ms=600,
    )
    telemetry = TelemetryStore(
        logs_dir=logs_dir,
        enable_transcript_logging=False,
        log_filename="benchmark_loopback.jsonl",
    )
    profile_store = ProfileStore(ROOT / "profiles")
    manager = RoomManager(
        settings=settings,
        profile_store=profile_store,
        telemetry=telemetry,
        driver_factory=lambda: _MockBenchmarkDriver(simulated_delay_s=0.002),
    )

    manager.register_peer(
        "bench-room",
        PeerConfig(peer_id="peer-a", display_name="You", hear_language="ur", ducking_enabled=False),
    )
    manager.register_peer(
        "bench-room",
        PeerConfig(peer_id="peer-b", display_name="Client", hear_language="en", ducking_enabled=True, ducking_gain=0.12),
    )

    chunker = PcmFrameChunker(sample_rate=16000, channels=1, frame_ms=20)
    frames = chunker.push(pcm_16k)
    rms_values = [int16_pcm_rms(f) for f in frames]

    # Measure direct ducking & ring buffer overhead
    ring = BoundedAudioRingBuffer(sample_rate=24000, frame_ms=20, prebuffer_ms=60, max_buffer_ms=600)
    sample_24k = resample_pcm_int16(frames[0], 16000, 24000)
    duck_mixed = mix_ducked_pcm(sample_24k, frames[0], duck_gain=0.12)
    ring.push(duck_mixed)

    start_wall = time.perf_counter()
    for frame in frames:
        await manager.ingest_peer_audio("bench-room", "peer-a", frame)
    # Allow async mock receiver to deliver trailing chunks
    await asyncio.sleep(0.05)

    popped_frames = 0
    underruns = 0
    for _ in range(len(frames)):
        out_frame, is_underrun = manager.pop_outbound_frame("bench-room", "peer-b")
        if out_frame:
            popped_frames += 1
        if is_underrun:
            underruns += 1

    elapsed_wall = time.perf_counter() - start_wall
    rtf = elapsed_wall / max(duration_s, 1e-6)
    telemetry.record_rtf(rtf, benchmark="mock_loopback", frames=len(frames))

    await manager.close_all()

    summary = telemetry.summary()
    report = {
        "mode": "mock",
        "duration_s": duration_s,
        "frames_processed": len(frames),
        "popped_frames": popped_frames,
        "loopback_underruns": underruns,
        "avg_rms": round(sum(rms_values) / max(len(rms_values), 1), 2),
        "duck_mix_bytes": len(duck_mixed),
        "wall_time_s": round(elapsed_wall, 4),
        "rtf": round(rtf, 4),
        "telemetry": summary,
    }
    telemetry.record("benchmark_summary", **report)
    print(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Loopback audio pipeline benchmark")
    parser.add_argument("--mock", action="store_true", help="Run deterministic offline synthetic benchmark")
    parser.add_argument("--duration", type=float, default=1.6, help="Synthetic audio duration in seconds")
    parser.add_argument("--logs-dir", type=str, default=str(ROOT / "logs"), help="Directory for JSONL outputs")
    args = parser.parse_args()

    if not args.mock:
        print("Live benchmark requires Phase 0 live Gemini credentials. Run with --mock for offline benchmark.")
        return 2

    asyncio.run(run_mock_benchmark(Path(args.logs_dir), args.duration))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
