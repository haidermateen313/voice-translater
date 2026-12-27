"""Bounded in-memory telemetry ring buffer with rotated, batched JSONL logging."""

from __future__ import annotations

import atexit
import json
import os
import re
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, TextIO

_THROTTLED_EVENT_TYPES = frozenset({"underruns", "queue_depth_ms", "dropped_bytes", "dropped_frames"})
_IMMEDIATE_FLUSH_TYPES = frozenset({"errors", "swaps", "caption", "ttfa_ms", "rtf", "benchmark_summary"})
_MAX_THROTTLE_KEYS = 512

_LOG_SECRET_RE = re.compile(
    r"(AQ\.\S+|Bearer\s+\S+|eyJ[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+\.[A-Za-z0-9\-_]+|"
    r"x-goog-api-key[:=]\s*\S+|(?:api[_-]?key|key)(?:=|%3D|[\"']?\s*:\s*[\"']?)[^\s\"'&,;)]+|"
    r"auth_tokens/\S+|AIza[0-9A-Za-z\-_]{10,})",
    re.IGNORECASE,
)


def _sanitize_text(text: str) -> str:
    return _LOG_SECRET_RE.sub("<REDACTED>", str(text or ""))


class TelemetryStore:
    """Records structured latency, audio health, swap, error, and optional caption events.

    Uses a persistent buffered JSONL handle with 5 MB x 3 file rotation and throttled
    disk writes for high-frequency events so live asyncio loops are never blocked.
    """

    def __init__(
        self,
        logs_dir: str | Path = "logs",
        enable_transcript_logging: bool = False,
        max_events: int = 1000,
        log_filename: str = "telemetry.jsonl",
        disk_throttle_seconds: float = 2.0,
        flush_batch_size: int = 20,
        flush_interval_seconds: float = 1.0,
        max_file_bytes: int = 5 * 1024 * 1024,
        backup_count: int = 3,
    ) -> None:
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.enable_transcript_logging = enable_transcript_logging
        self.log_path = self.logs_dir / log_filename
        self.disk_throttle_seconds = max(0.0, float(disk_throttle_seconds))
        self.flush_batch_size = max(1, int(flush_batch_size))
        self.flush_interval_seconds = max(0.0, float(flush_interval_seconds))
        self.max_file_bytes = max(1024, int(max_file_bytes))
        self.backup_count = max(0, int(backup_count))

        self._lock = threading.Lock()
        self._events: deque[dict[str, Any]] = deque(maxlen=max_events)
        self._ttfa_samples: deque[float] = deque(maxlen=200)
        self._rtf_samples: deque[float] = deque(maxlen=200)
        self._queue_depth_samples: deque[float] = deque(maxlen=200)

        self._underruns = 0
        self._dropped_bytes = 0
        self._errors = 0
        self._swaps = 0
        self._captions = 0
        self._latest_ttfa_ms: float | None = None
        self._latest_queue_depth_ms: float = 0.0

        self._fh: TextIO | None = None
        self._pending_lines: list[str] = []
        self._last_flush_ts: float = time.monotonic()
        self._last_disk_write_by_key: dict[tuple[str, str, str], float] = {}
        atexit.register(self.close)

    def record(self, event_type: str, **fields: Any) -> dict[str, Any]:
        """Record a structured event in memory and write/batch to JSONL on disk."""
        if event_type == "caption" and not self.enable_transcript_logging:
            with self._lock:
                self._captions += 1
            return {
                "ts": time.time(),
                "type": "caption",
                "logged": False,
            }

        event: dict[str, Any] = {
            "ts": round(time.time(), 4),
            "type": event_type,
            **fields,
        }

        with self._lock:
            self._events.append(event)
            self._update_counters_locked(event_type, fields)
            if self._should_write_disk_locked(event_type, fields):
                self._append_jsonl_locked(event, immediate=event_type in _IMMEDIATE_FLUSH_TYPES)

        return event

    def record_ttfa(self, ttfa_ms: float, **fields: Any) -> dict[str, Any]:
        return self.record("ttfa_ms", value=round(float(ttfa_ms), 2), **fields)

    def record_rtf(self, rtf: float, **fields: Any) -> dict[str, Any]:
        return self.record("rtf", value=round(float(rtf), 4), **fields)

    def record_queue_depth(self, queue_depth_ms: float, **fields: Any) -> dict[str, Any]:
        return self.record("queue_depth_ms", value=round(float(queue_depth_ms), 2), **fields)

    def record_underrun(self, count: int = 1, **fields: Any) -> dict[str, Any]:
        return self.record("underruns", count=int(count), **fields)

    def record_dropped_bytes(self, count: int, **fields: Any) -> dict[str, Any]:
        return self.record("dropped_bytes", count=int(count), **fields)

    def record_swap(self, mode: str, reason: str, **fields: Any) -> dict[str, Any]:
        return self.record("swaps", mode=mode, reason=reason, **fields)

    def record_error(self, message: str, **fields: Any) -> dict[str, Any]:
        safe_msg = _sanitize_text(message)
        return self.record("errors", message=safe_msg, **fields)

    def record_caption(
        self,
        room_id: str,
        sender_peer_id: str,
        target_peer_id: str,
        input_text: str | None = None,
        output_text: str | None = None,
    ) -> dict[str, Any]:
        return self.record(
            "caption",
            room_id=room_id,
            sender_peer_id=sender_peer_id,
            target_peer_id=target_peer_id,
            input_text=input_text,
            output_text=output_text,
        )

    def _update_counters_locked(self, event_type: str, fields: dict[str, Any]) -> None:
        if event_type == "ttfa_ms" and "value" in fields:
            val = float(fields["value"])
            self._ttfa_samples.append(val)
            self._latest_ttfa_ms = val
        elif event_type == "rtf" and "value" in fields:
            self._rtf_samples.append(float(fields["value"]))
        elif event_type == "queue_depth_ms" and "value" in fields:
            val = float(fields["value"])
            self._queue_depth_samples.append(val)
            self._latest_queue_depth_ms = val
        elif event_type == "underruns":
            self._underruns += int(fields.get("count", 1))
        elif event_type in ("dropped_bytes", "dropped_frames"):
            self._dropped_bytes += int(fields.get("count", 1))
        elif event_type == "errors":
            self._errors += 1
        elif event_type == "swaps":
            self._swaps += 1
        elif event_type == "caption":
            self._captions += 1

    def _should_write_disk_locked(self, event_type: str, fields: dict[str, Any]) -> bool:
        if event_type not in _THROTTLED_EVENT_TYPES or self.disk_throttle_seconds <= 0:
            return True
        now = time.monotonic()
        key = (
            event_type,
            str(fields.get("room_id", "")),
            str(fields.get("target_peer_id", "")),
        )
        last = self._last_disk_write_by_key.get(key)
        if last is not None and (now - last) < self.disk_throttle_seconds:
            return False
        if len(self._last_disk_write_by_key) >= _MAX_THROTTLE_KEYS:
            cutoff = now - (self.disk_throttle_seconds * 4.0)
            stale = [k for k, ts in self._last_disk_write_by_key.items() if ts < cutoff]
            for k in stale:
                self._last_disk_write_by_key.pop(k, None)
            if len(self._last_disk_write_by_key) >= _MAX_THROTTLE_KEYS:
                oldest_key = min(self._last_disk_write_by_key, key=self._last_disk_write_by_key.get)  # type: ignore[arg-type]
                self._last_disk_write_by_key.pop(oldest_key, None)
        self._last_disk_write_by_key[key] = now
        return True

    def _rotate_if_needed_locked(self) -> None:
        if self.backup_count <= 0:
            return
        try:
            if not self.log_path.is_file():
                return
            if self.log_path.stat().st_size < self.max_file_bytes:
                return
            if self._fh is not None and not self._fh.closed:
                self._fh.close()
            self._fh = None
            for idx in range(self.backup_count, 0, -1):
                src = self.log_path if idx == 1 else self.log_path.with_name(f"{self.log_path.name}.{idx - 1}")
                dst = self.log_path.with_name(f"{self.log_path.name}.{idx}")
                if src.exists():
                    os.replace(src, dst)
        except OSError:
            pass

    def _append_jsonl_locked(self, event: dict[str, Any], immediate: bool = False) -> None:
        self._pending_lines.append(json.dumps(event, ensure_ascii=False) + "\n")
        now = time.monotonic()
        if (
            immediate
            or len(self._pending_lines) >= self.flush_batch_size
            or (now - self._last_flush_ts) >= self.flush_interval_seconds
        ):
            self._flush_locked()

    def _flush_locked(self) -> None:
        if not self._pending_lines:
            return
        payload = "".join(self._pending_lines)
        self._pending_lines.clear()
        self._last_flush_ts = time.monotonic()
        try:
            self._rotate_if_needed_locked()
            if self._fh is None or self._fh.closed:
                self._fh = self.log_path.open("a", encoding="utf-8")
            self._fh.write(payload)
            self._fh.flush()
        except OSError:
            try:
                if self._fh is not None:
                    self._fh.close()
            except OSError:
                pass
            self._fh = None

    def flush(self) -> None:
        """Flush any buffered JSONL lines to disk."""
        with self._lock:
            self._flush_locked()

    def close(self) -> None:
        """Flush and close the persistent JSONL file handle."""
        with self._lock:
            self._flush_locked()
            if self._fh is not None and not self._fh.closed:
                try:
                    self._fh.close()
                except OSError:
                    pass
            self._fh = None

    @staticmethod
    def _percentile(samples: list[float], pct: float) -> float | None:
        if not samples:
            return None
        ordered = sorted(samples)
        idx = int(round((pct / 100.0) * (len(ordered) - 1)))
        idx = max(0, min(len(ordered) - 1, idx))
        return round(ordered[idx], 2)

    def recent_events(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return the most recent in-memory telemetry events."""
        with self._lock:
            if limit <= 0:
                return []
            return list(self._events)[-limit:]

    def summary(self) -> dict[str, Any]:
        """Return aggregated metrics suitable for `/api/metrics` and dashboards."""
        with self._lock:
            ttfa_list = list(self._ttfa_samples)
            rtf_list = list(self._rtf_samples)
            q_list = list(self._queue_depth_samples)

            avg_ttfa = round(sum(ttfa_list) / len(ttfa_list), 2) if ttfa_list else None
            avg_rtf = round(sum(rtf_list) / len(rtf_list), 4) if rtf_list else None
            max_q = round(max(q_list), 2) if q_list else 0.0

            return {
                "event_count": len(self._events),
                "ttfa_ms": {
                    "latest": round(self._latest_ttfa_ms, 2) if self._latest_ttfa_ms is not None else None,
                    "avg": avg_ttfa,
                    "p50": self._percentile(ttfa_list, 50),
                    "p95": self._percentile(ttfa_list, 95),
                    "samples": len(ttfa_list),
                },
                "rtf": {
                    "avg": avg_rtf,
                    "p95": self._percentile(rtf_list, 95),
                    "samples": len(rtf_list),
                },
                "queue_depth_ms": {
                    "latest": round(self._latest_queue_depth_ms, 2),
                    "max": max_q,
                },
                "underruns": self._underruns,
                "dropped_bytes": self._dropped_bytes,
                "dropped_frames": self._dropped_bytes,
                "errors": self._errors,
                "swaps": self._swaps,
                "captions": self._captions,
                "transcript_logging_enabled": self.enable_transcript_logging,
            }
