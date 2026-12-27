"""Unit tests for backend.audio_pipeline."""

from __future__ import annotations

import numpy as np

from backend.audio_pipeline import (
    BoundedAudioRingBuffer,
    PcmFrameChunker,
    StatefulResampler,
    int16_pcm_rms,
    mix_ducked_pcm,
    resample_pcm_int16,
)


def _tone(freq_hz: float, amp: int, sample_rate: int, duration_s: float) -> bytes:
    n = int(sample_rate * duration_s)
    t = np.arange(n, dtype=np.float32) / sample_rate
    data = amp * np.sin(2.0 * np.pi * freq_hz * t)
    return np.clip(np.rint(data), -32768, 32767).astype(np.int16).tobytes()


def test_int16_pcm_rms_silence_and_signal():
    assert int16_pcm_rms(b"") == 0.0
    assert int16_pcm_rms(b"\x00") == 0.0
    silence = b"\x00\x00" * 320
    assert int16_pcm_rms(silence) == 0.0

    signal = _tone(440.0, 10000, 16000, 0.1)
    rms = int16_pcm_rms(signal)
    assert 6800.0 < rms < 7300.0


def test_pcm_frame_chunker_exact_framing_and_flush():
    chunker = PcmFrameChunker(sample_rate=16000, channels=1, frame_ms=20)
    assert chunker.frame_bytes == 640

    # Push 1000 bytes -> 1 frame of 640, 360 remainder
    frames = chunker.push(b"\x01\x02" * 500)
    assert len(frames) == 1
    assert len(frames[0]) == 640
    assert chunker.buffered_bytes == 360

    # Push 280 more -> 1 more frame, 0 remainder
    frames2 = chunker.push(b"\x03\x04" * 140)
    assert len(frames2) == 1
    assert len(frames2[0]) == 640
    assert chunker.buffered_bytes == 0

    chunker.push(b"\x05\x06" * 50)
    flushed = chunker.flush(pad_silence=True)
    assert flushed is not None and len(flushed) == 640
    assert chunker.buffered_bytes == 0


def test_bounded_ring_buffer_prebuffer_cap_and_underrun():
    # 24kHz mono int16: 20ms frame = 480 samples = 960 bytes
    ring = BoundedAudioRingBuffer(sample_rate=24000, frame_ms=20, prebuffer_ms=60, max_buffer_ms=120)
    assert ring.frame_bytes == 960

    # Push 40ms (< 60ms prebuffer) -> pop returns silence + underrun=True
    ring.push(b"\x10\x00" * 960)  # 40ms
    frame, underrun = ring.pop_frame()
    assert underrun is True
    assert frame == b"\x00" * 960
    assert ring.underrun_count == 1

    # Push 20ms more -> primed at 60ms
    ring.push(b"\x20\x00" * 480)
    frame2, underrun2 = ring.pop_frame()
    assert underrun2 is False
    assert len(frame2) == 960

    # Overfill beyond 120ms (5760 bytes) -> oldest bytes dropped
    dropped = ring.push(b"\x30\x00" * 4000)  # 8000 bytes
    assert dropped > 0
    assert ring.dropped_count == dropped
    assert ring.buffered_ms <= 120.0

    ring.clear()
    assert ring.buffered_ms == 0.0
    # Cleanly empty buffer emits silence with is_underrun=False (idle silence != underrun).
    frame3, underrun3 = ring.pop_frame()
    assert underrun3 is False
    assert frame3 == b"\x00" * 960
    assert ring.underrun_count == 1


def test_bounded_ring_buffer_stays_primed_across_empty_gaps():
    ring = BoundedAudioRingBuffer(sample_rate=24000, frame_ms=20, prebuffer_ms=40, max_buffer_ms=500)
    # Prime with 40ms (2 frames)
    ring.push(b"\x10\x00" * 960)
    f1, u1 = ring.pop_frame()
    f2, u2 = ring.pop_frame()
    assert not u1 and not u2
    assert len(f1) == 960 and len(f2) == 960

    # Empty gap between turns: emits silence without counting as underrun, stays primed.
    gap, u_gap = ring.pop_frame()
    assert u_gap is False
    assert gap == b"\x00" * 960
    assert ring.underrun_count == 0

    # Next single 20ms frame plays IMMEDIATELY without waiting for 40ms re-prime!
    ring.push(b"\x22\x00" * 480)
    f3, u3 = ring.pop_frame()
    assert u3 is False
    assert f3 == b"\x22\x00" * 480

    # Partial frame (< 960 bytes) flushes IMMEDIATELY with 2.5ms fade-out (zero hole, no underrun!).
    ring.push(b"\x33\x10" * 100)
    flushed_tail, u_flushed = ring.pop_frame()
    assert u_flushed is False
    assert len(flushed_tail) == 960
    assert ring.buffered_bytes == 0
    # Verify tail faded down to zero rather than abrupt hard step
    tail_arr = np.frombuffer(flushed_tail, dtype=np.int16)
    assert tail_arr[99] < tail_arr[0]
    assert int(tail_arr[-1]) == 0


def test_bounded_ring_buffer_odd_byte_carry_and_12000_tail():
    ring = BoundedAudioRingBuffer(sample_rate=24000, frame_ms=20, prebuffer_ms=0, max_buffer_ms=1200)
    # Split a 2-byte sample across two odd-length pushes -> value must stay intact (0x0201).
    ring.push(b"\x01")
    assert ring.buffered_bytes == 0
    ring.push(b"\x02" + b"\x00" * 958)
    frame, underrun = ring.pop_frame()
    assert underrun is False
    assert frame[:2] == b"\x01\x02"

    # Gemini 250ms chunk = 12,000 B = 12 full 960 B frames + 480 B stranded tail.
    ring.clear()
    ring.push(b"\x10\x10" * 6000)
    for _ in range(12):
        f, u = ring.pop_frame()
        assert len(f) == 960 and not u
    assert ring.buffered_bytes == 480
    # Zero-hole immediate faded flush (NO preceding 20ms zero hole, NO underrun spike!).
    f_tail, u_tail = ring.pop_frame()
    assert u_tail is False and len(f_tail) == 960
    assert ring.buffered_bytes == 0
    arr = np.frombuffer(f_tail, dtype=np.int16)
    assert int(arr[239]) == 0  # faded down cleanly before zero-padding
    assert ring.underrun_count == 0


def test_stateful_resampler_phase_continuity_across_chunks():
    resampler = StatefulResampler(16000, 24000)
    # Continuous 440 Hz sine wave split into 20ms (320-sample) chunks @ 16kHz
    n = 320 * 4
    t = np.arange(n, dtype=np.float32) / 16000.0
    full = np.clip(np.rint(12000.0 * np.sin(2.0 * np.pi * 440.0 * t)), -32768, 32767).astype(np.int16)
    chunks_out = [np.frombuffer(resampler.process(full[i : i + 320].tobytes()), dtype=np.int16) for i in range(0, n, 320)]
    joined = np.concatenate(chunks_out).astype(np.float32)
    # Compare derivative at chunk boundaries vs interior -> no giant jump / flat duplicate sample.
    diffs = np.abs(np.diff(joined))
    assert float(np.max(diffs)) < 1600.0
    # Verify non-duplicate smooth transition across chunk 0 -> chunk 1 boundary
    assert joined[len(chunks_out[0])] != joined[len(chunks_out[0]) - 1]


def test_mix_ducked_pcm_and_resample():
    raw_16k = np.full(320, 10000, dtype=np.int16).tobytes()  # 20ms @ 16k
    trans_24k = np.full(480, 1000, dtype=np.int16).tobytes()  # 20ms @ 24k

    resampled = resample_pcm_int16(raw_16k, 16000, 24000)
    assert len(resampled) == 960  # 480 samples * 2 bytes

    mixed = mix_ducked_pcm(trans_24k, raw_16k, duck_gain=0.12)
    assert len(mixed) == 960
    arr = np.frombuffer(mixed, dtype=np.int16)
    # 1000 + 10000 * 0.12 = 2200
    assert np.allclose(arr, 2200, atol=2)

    # Clip safety at max int16
    loud = np.full(480, 32000, dtype=np.int16).tobytes()
    clipped = mix_ducked_pcm(loud, raw_16k, duck_gain=1.0)
    assert int(np.frombuffer(clipped, dtype=np.int16).max()) == 32767
