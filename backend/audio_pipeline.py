"""Pure-NumPy audio pipeline helpers for PCM framing, buffering, RMS gating, and ducking."""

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


def resample_pcm_int16(
    data: bytes,
    src_rate: int,
    dst_rate: int,
    prev_sample: float | None = None,
) -> bytes:
    """Resample mono int16 PCM using phase-continuous NumPy linear interpolation.

    Using `step = src_rate / dst_rate` (instead of `linspace(0, src_len - 1, dst_len)`)
    avoids 20 ms chunk-boundary phase jumps and 50 Hz buzz on streaming audio.
    When `prev_sample` is provided, sample index `-1` interpolates smoothly from the
    previous chunk's final sample.
    """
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
        step = src_rate / dst_rate
        if prev_sample is not None:
            extended = np.empty(src_len + 1, dtype=np.float32)
            extended[0] = float(prev_sample)
            extended[1:] = samples
            src_x = np.arange(-1, src_len, dtype=np.float32)
            dst_x = (np.arange(dst_len, dtype=np.float32) * step) - (1.0 - step)
            dst_x = np.clip(dst_x, -1.0, float(src_len - 1))
            out = np.interp(dst_x, src_x, extended)
        else:
            src_x = np.arange(src_len, dtype=np.float32)
            dst_x = np.clip(np.arange(dst_len, dtype=np.float32) * step, 0.0, float(src_len - 1))
            out = np.interp(dst_x, src_x, samples)
    return np.clip(np.rint(out), -32768, 32767).astype(np.int16).tobytes()


class StatefulResampler:
    """Phase-continuous mono int16 linear resampler carrying the last sample across chunks."""

    def __init__(self, src_rate: int = 16000, dst_rate: int = 24000) -> None:
        if src_rate <= 0 or dst_rate <= 0:
            raise ValueError("Sample rates must be positive integers.")
        self.src_rate = src_rate
        self.dst_rate = dst_rate
        self._last_sample: float | None = None

    def process(self, data: bytes) -> bytes:
        aligned = _align_int16(data)
        if not aligned or self.src_rate == self.dst_rate:
            return aligned
        out = resample_pcm_int16(
            aligned,
            self.src_rate,
            self.dst_rate,
            prev_sample=self._last_sample,
        )
        self._last_sample = float(np.frombuffer(aligned[-2:], dtype=np.int16)[0])
        return out

    def reset(self) -> None:
        self._last_sample = None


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
        """Append PCM bytes and return zero or more complete frames."""
        if not pcm_bytes:
            return []
        self._buf.extend(pcm_bytes)
        frames: list[bytes] = []
        while len(self._buf) >= self.frame_bytes:
            frames.append(bytes(self._buf[: self.frame_bytes]))
            del self._buf[: self.frame_bytes]
        return frames

    def flush(self, pad_silence: bool = False) -> bytes | None:
        """Flush any remaining partial frame, optionally zero-padding to frame size."""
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
    """Bounded mono int16 PCM jitter/playback buffer with odd-byte carry and tail flushing."""

    def __init__(
        self,
        sample_rate: int = 24000,
        frame_ms: int = 20,
        prebuffer_ms: int = 0,
        max_buffer_ms: int = 1200,
        partial_tail_flush_ticks: int = 2,
    ) -> None:
        if sample_rate <= 0 or frame_ms <= 0 or max_buffer_ms <= 0:
            raise ValueError("sample_rate, frame_ms, and max_buffer_ms must be positive.")
        if prebuffer_ms < 0:
            raise ValueError("prebuffer_ms must be >= 0.")
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.prebuffer_ms = prebuffer_ms
        self.max_buffer_ms = max_buffer_ms
        self.partial_tail_flush_ticks = max(1, int(partial_tail_flush_ticks))

        self.bytes_per_sample = 2
        self.bytes_per_ms = sample_rate * self.bytes_per_sample / 1000.0
        self.frame_bytes = int(round(sample_rate * frame_ms / 1000.0)) * self.bytes_per_sample
        self.prebuffer_bytes = int(round(sample_rate * prebuffer_ms / 1000.0)) * self.bytes_per_sample
        self.max_buffer_bytes = max(
            self.frame_bytes,
            int(round(sample_rate * max_buffer_ms / 1000.0)) * self.bytes_per_sample,
        )
        self._silence_frame = b"\x00" * self.frame_bytes

        self._buf = bytearray()
        self._carry_byte: bytes = b""
        self._primed = self.prebuffer_bytes == 0
        self._partial_ticks = 0
        self.underrun_count = 0
        self.dropped_count = 0

    def push(self, pcm_bytes: bytes) -> int:
        """Append PCM bytes (preserving any odd carry-over byte), drop oldest past cap.

        Returns the number of dropped bytes.
        """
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
        self._partial_ticks = 0
        dropped = 0
        if len(self._buf) > self.max_buffer_bytes:
            excess = len(self._buf) - self.max_buffer_bytes
            if excess & 1:
                excess += 1
            del self._buf[:excess]
            dropped = excess
            self.dropped_count += excess
        if not self._primed and len(self._buf) >= self.prebuffer_bytes:
            self._primed = True
        return dropped

    def flush_tail(self) -> bytes | None:
        """Zero-pad and emit any stranded sub-frame tail (< frame_bytes)."""
        if not self._buf:
            return None
        tail = bytes(self._buf)
        self._buf.clear()
        self._partial_ticks = 0
        if len(tail) & 1:
            tail = tail[:-1]
        if not tail:
            return None
        if len(tail) < self.frame_bytes:
            tail = tail + b"\x00" * (self.frame_bytes - len(tail))
        elif len(tail) > self.frame_bytes:
            tail = tail[: self.frame_bytes]
        return tail

    def pop_frame(self) -> tuple[bytes, bool]:
        """Pop exactly one frame of PCM.

        Returns `(frame_bytes, is_underrun)`.
        - Once primed, `_primed` stays True across normal empty-buffer silence gaps.
        - Cleanly empty buffer emits silence with `is_underrun=False`.
        - Stranded partial tail (e.g. `480 B` left from Gemini's `12,000 B` / 250 ms
          chunks) is zero-padded and flushed after `partial_tail_flush_ticks` consecutive
          ticks so underruns don't repeat 50x/sec indefinitely.
        """
        if not self._primed:
            if self._buf:
                self.underrun_count += 1
                return self._silence_frame, True
            return self._silence_frame, False
        if len(self._buf) == 0:
            self._partial_ticks = 0
            return self._silence_frame, False
        if len(self._buf) < self.frame_bytes:
            self._partial_ticks += 1
            if self._partial_ticks >= self.partial_tail_flush_ticks:
                flushed = self.flush_tail()
                if flushed is not None:
                    return flushed, False
            self.underrun_count += 1
            return self._silence_frame, True
        self._partial_ticks = 0
        frame = bytes(self._buf[: self.frame_bytes])
        del self._buf[: self.frame_bytes]
        return frame, False

    def clear(self) -> None:
        """Discard queued audio, carry byte, and reset prebuffer state."""
        self._buf.clear()
        self._carry_byte = b""
        self._partial_ticks = 0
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
    prev_raw_sample: float | None = None,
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

    raw_resampled_bytes = resample_pcm_int16(
        raw_aligned,
        raw_rate,
        translated_rate,
        prev_sample=prev_raw_sample,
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
