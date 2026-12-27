"""Pure-NumPy audio pipeline helpers for studio-clean PCM framing, fades, buffering, and ducking."""

from __future__ import annotations

import numpy as np


def _align_int16(data: bytes) -> bytes:
    """Truncate a dangling odd byte so bytes align cleanly to int16 samples."""
    if len(data) & 1:
        return data[:-1]
    return data


def int16_pcm_rms(data: bytes) -> float:
    """Compute root-mean-square energy of mono/interleaved int16 PCM in [0.0, 32768.0]."""
    aligned = _align_int16(data)
    if not aligned:
        return 0.0
    samples = np.frombuffer(aligned, dtype=np.int16).astype(np.float32)
    return float(np.sqrt(np.mean(samples * samples)))


def apply_fade_int16(
    data: bytes,
    *,
    fade_in_samples: int = 0,
    fade_out_samples: int = 0,
) -> bytes:
    """Apply smooth linear fade-in and/or fade-out ramps to eliminate clicks/pops."""
    aligned = _align_int16(data)
    if not aligned or (fade_in_samples <= 0 and fade_out_samples <= 0):
        return aligned
    samples = np.frombuffer(aligned, dtype=np.int16).astype(np.float32).copy()
    n = samples.shape[0]
    if n == 0:
        return aligned
    if fade_in_samples > 0:
        k = min(n, int(fade_in_samples))
        samples[:k] *= np.linspace(0.0, 1.0, num=k, dtype=np.float32)
    if fade_out_samples > 0:
        k = min(n, int(fade_out_samples))
        samples[n - k :] *= np.linspace(1.0, 0.0, num=k, dtype=np.float32)
    return np.clip(np.rint(samples), -32768, 32767).astype(np.int16).tobytes()


def resample_pcm_int16(
    data: bytes,
    src_rate: int,
    dst_rate: int,
) -> bytes:
    """Resample mono int16 PCM using fast NumPy linear interpolation."""
    if src_rate <= 0 or dst_rate <= 0:
        raise ValueError("Sample rates must be positive integers.")
    aligned = _align_int16(data)
    if not aligned or src_rate == dst_rate:
        return aligned
    samples = np.frombuffer(aligned, dtype=np.int16).astype(np.float32)
    src_len = samples.shape[0]
    if src_len == 0:
        return b""
    dst_len = max(1, int(round(src_len * (dst_rate / src_rate))))
    if src_len == 1:
        out = np.full(dst_len, samples[0], dtype=np.float32)
    else:
        src_x = np.arange(src_len, dtype=np.float32)
        dst_x = np.linspace(0.0, float(src_len - 1), num=dst_len, dtype=np.float32)
        out = np.interp(dst_x, src_x, samples)
    return np.clip(np.rint(out), -32768, 32767).astype(np.int16).tobytes()


class StatefulResampler:
    """Exact fractional-phase continuous mono int16 linear resampler across chunks.

    Carries the last input sample AND exact fractional phase remainder so consecutive
    20 ms chunks interpolate smoothly with zero duplicate flat samples or 50 Hz buzz.
    """

    def __init__(self, src_rate: int = 16000, dst_rate: int = 24000) -> None:
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError("Sample rates must be positive integers.")
        self.src_rate = src_rate
        self.dst_rate = dst_rate
        self._step = src_rate / dst_rate
        self._phase: float = 0.0
        self._prev_sample: float | None = None

    def process(self, data: bytes) -> bytes:
        aligned = _align_int16(data)
        if not aligned or self.src_rate == self.dst_rate:
            return aligned
        samples = np.frombuffer(aligned, dtype=np.int16).astype(np.float32)
        n = samples.shape[0]
        if n == 0:
            return b""

        if self._prev_sample is None:
            buf = samples
            pos = self._phase
        else:
            buf = np.empty(n + 1, dtype=np.float32)
            buf[0] = self._prev_sample
            buf[1:] = samples
            pos = self._phase + 1.0

        max_pos = float(buf.shape[0] - 1)
        if pos > max_pos:
            self._prev_sample = float(samples[-1])
            self._phase = pos - float(buf.shape[0] - 1) - 1.0
            return b""

        count = int((max_pos - pos) / self._step) + 1
        positions = pos + np.arange(count, dtype=np.float64) * self._step
        # Guard against floating-point overshoot beyond max_pos
        while positions.size > 0 and positions[-1] > max_pos:
            positions = positions[:-1]
        if positions.size == 0:
            self._prev_sample = float(samples[-1])
            self._phase = pos - max_pos
            return b""

        idx = np.floor(positions).astype(np.int64)
        frac = (positions - idx).astype(np.float32)
        idx_next = np.minimum(idx + 1, buf.shape[0] - 1)
        out = buf[idx] * (1.0 - frac) + buf[idx_next] * frac

        next_pos = float(positions[-1]) + self._step
        self._phase = next_pos - float(buf.shape[0] - 1) - 1.0
        self._prev_sample = float(samples[-1])
        return np.clip(np.rint(out), -32768, 32767).astype(np.int16).tobytes()

    def reset(self) -> None:
        self._phase = 0.0
        self._prev_sample = None


class PcmFrameChunker:
    """Accumulates arbitrary int16 PCM byte chunks and emits exact fixed-duration frames."""

    def __init__(self, sample_rate: int = 16000, channels: int = 1, frame_ms: int = 20) -> None:
        if sample_rate <= 0 or channels <= 0 or frame_ms <= 0:
            raise ValueError("sample_rate, channels, and frame_ms must be positive.")
        self.sample_rate = sample_rate
        self.channels = channels
        self.frame_ms = frame_ms
        self.samples_per_frame = int(round(sample_rate * frame_ms / 1000.0))
        self.frame_bytes = self.samples_per_frame * channels * 2
        self._buf = bytearray()

    def push(self, pcm_bytes: bytes) -> list[bytes]:
        if not pcm_bytes:
            return []
        self._buf.extend(pcm_bytes)
        frames: list[bytes] = []
        while len(self._buf) >= self.frame_bytes:
            frames.append(bytes(self._buf[: self.frame_bytes]))
            del self._buf[: self.frame_bytes]
        return frames

    def flush(self, pad_silence: bool = False) -> bytes | None:
        if not self._buf:
            return None
        rem = bytes(self._buf)
        if len(rem) & 1:
            rem = rem[:-1]
        self._buf.clear()
        if not rem:
            return None
        if pad_silence and len(rem) < self.frame_bytes:
            rem = rem + b"\x00" * (self.frame_bytes - len(rem))
        return rem

    def clear(self) -> None:
        self._buf.clear()

    @property
    def buffered_bytes(self) -> int:
        return len(self._buf)


class BoundedAudioRingBuffer:
    """Bounded mono int16 PCM jitter buffer with odd-byte carry and zero-hole faded tail flush."""

    def __init__(
        self,
        sample_rate: int = 24000,
        frame_ms: int = 20,
        prebuffer_ms: int = 20,
        max_buffer_ms: int = 1200,
    ) -> None:
        if sample_rate <= 0 or frame_ms <= 0 or max_buffer_ms <= 0:
            raise ValueError("sample_rate, frame_ms, and max_buffer_ms must be positive.")
        if prebuffer_ms < 0:
            raise ValueError("prebuffer_ms must be >= 0.")
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.prebuffer_ms = prebuffer_ms
        self.max_buffer_ms = max_buffer_ms

        self.bytes_per_sample = 2
        self.bytes_per_ms = sample_rate * self.bytes_per_sample / 1000.0
        self.frame_bytes = int(round(sample_rate * frame_ms / 1000.0)) * self.bytes_per_sample
        self.prebuffer_bytes = int(round(sample_rate * prebuffer_ms / 1000.0)) * self.bytes_per_sample
        self.max_buffer_bytes = max(
            self.frame_bytes,
            int(round(sample_rate * max_buffer_ms / 1000.0)) * self.bytes_per_sample,
        )
        # 2.5 ms tail fade-out (60 samples @ 24kHz) and 2 ms drop-cut fade (48 samples @ 24kHz)
        self._tail_fade_samples = max(8, int(round(sample_rate * 0.0025)))
        self._drop_fade_samples = max(8, int(round(sample_rate * 0.002)))
        self._silence_frame = b"\x00" * self.frame_bytes

        self._buf = bytearray()
        self._carry_byte: bytes = b""
        self._primed = self.prebuffer_bytes == 0
        self.underrun_count = 0
        self.dropped_count = 0

    def push(self, pcm_bytes: bytes) -> int:
        """Append PCM bytes (carrying odd bytes), drop oldest past cap with 2 ms fade-in."""
        if not pcm_bytes:
            return 0
        chunk = self._carry_byte + pcm_bytes
        if len(chunk) & 1:
            self._carry_byte = chunk[-1:]
            chunk = chunk[:-1]
        else:
            self._carry_byte = b""
        if not chunk:
            return 0

        self._buf.extend(chunk)
        dropped = 0
        if len(self._buf) > self.max_buffer_bytes:
            excess = len(self._buf) - self.max_buffer_bytes
            if excess & 1:
                excess += 1
            del self._buf[:excess]
            dropped = excess
            self.dropped_count += excess
            # Apply 2 ms fade-in at new head to eliminate hard cut pop after drop-oldest.
            fade_bytes = min(len(self._buf), self._drop_fade_samples * 2)
            if fade_bytes >= 2:
                self._buf[:fade_bytes] = apply_fade_int16(
                    bytes(self._buf[:fade_bytes]),
                    fade_in_samples=fade_bytes // 2,
                )
        if not self._primed and len(self._buf) >= self.prebuffer_bytes:
            self._primed = True
        return dropped

    def flush_tail(self) -> bytes | None:
        """Apply 2.5 ms fade-out, zero-pad to frame_bytes, and emit any stranded sub-frame tail."""
        if not self._buf:
            return None
        tail = bytes(self._buf)
        self._buf.clear()
        if len(tail) & 1:
            tail = tail[:-1]
        if not tail:
            return None
        if len(tail) > self.frame_bytes:
            tail = tail[: self.frame_bytes]
        faded = apply_fade_int16(tail, fade_out_samples=min(len(tail) // 2, self._tail_fade_samples))
        if len(faded) < self.frame_bytes:
            faded = faded + b"\x00" * (self.frame_bytes - len(faded))
        return faded

    def pop_frame(self) -> tuple[bytes, bool]:
        """Pop exactly one frame of PCM with zero-hole faded tail flush.

        - Once primed, `_primed` stays True across normal empty-buffer silence gaps.
        - Cleanly empty buffer emits silence with `is_underrun=False`.
        - Stranded partial tail (`0 < len < frame_bytes`, e.g. `480 B` from Gemini's
          `12,000 B` / 250 ms bursts) is faded out (2.5 ms), zero-padded, and emitted
          IMMEDIATELY with zero preceding 20 ms silence hole!
        """
        if not self._primed:
            if self._buf:
                self.underrun_count += 1
                return self._silence_frame, True
            return self._silence_frame, False
        if len(self._buf) == 0:
            return self._silence_frame, False
        if len(self._buf) < self.frame_bytes:
            flushed = self.flush_tail()
            if flushed is not None:
                return flushed, False
            return self._silence_frame, False
        frame = bytes(self._buf[: self.frame_bytes])
        del self._buf[: self.frame_bytes]
        return frame, False

    def clear(self) -> None:
        """Discard queued audio, carry byte, and reset prebuffer state."""
        self._buf.clear()
        self._carry_byte = b""
        self._primed = self.prebuffer_bytes == 0

    @property
    def buffered_bytes(self) -> int:
        return len(self._buf)

    @property
    def buffered_ms(self) -> float:
        return round(len(self._buf) / self.bytes_per_ms, 2)


def mix_ducked_pcm(
    translated_24k: bytes,
    raw_16k: bytes,
    duck_gain: float,
    translated_rate: int = 24000,
    raw_rate: int = 16000,
    resampler: StatefulResampler | None = None,
) -> bytes:
    """Mix attenuated raw speaker audio beneath translated audio using pure NumPy."""
    gain = float(max(0.0, min(1.0, duck_gain)))
    trans_aligned = _align_int16(translated_24k)
    if not trans_aligned:
        return b""
    raw_aligned = _align_int16(raw_16k)
    if gain <= 0.0 or not raw_aligned:
        return trans_aligned

    trans_samples = np.frombuffer(trans_aligned, dtype=np.int16).astype(np.float32)
    target_len = trans_samples.shape[0]

    raw_resampled_bytes = (
        resampler.process(raw_aligned)
        if resampler is not None
        else resample_pcm_int16(raw_aligned, raw_rate, translated_rate)
    )
    raw_samples = np.frombuffer(raw_resampled_bytes, dtype=np.int16).astype(np.float32)

    if raw_samples.shape[0] < target_len:
        padded = np.zeros(target_len, dtype=np.float32)
        padded[: raw_samples.shape[0]] = raw_samples
        raw_samples = padded
    elif raw_samples.shape[0] > target_len:
        raw_samples = raw_samples[:target_len]

    mixed = trans_samples + raw_samples * gain
    return np.clip(np.rint(mixed), -32768, 32767).astype(np.int16).tobytes()
