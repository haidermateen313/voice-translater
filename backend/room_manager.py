"""2-peer translation room manager with Host controls, noise-gated ducking, preroll, and resilience."""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.audio_pipeline import (
    BoundedAudioRingBuffer,
    StatefulResampler,
    apply_fade_int16,
    int16_pcm_rms,
    mix_ducked_pcm,
)
from backend.config import Settings
from backend.profile_store import ProfileStore
from backend.room_transport import RoomTransport
from backend.telemetry import TelemetryStore
from backend.translator_session import (
    GeminiLiveDriver,
    TranslationOutput,
    TranslatorDriver,
    TranslatorSession,
    classify_gemini_error,
    is_rate_limit_error,
    sanitize_error_message,
)

logger = logging.getLogger(__name__)

DriverFactory = Callable[[], TranslatorDriver]


class PeerConfig(BaseModel):
    """Per-peer language, voice, profile, role, and ducking preferences."""

    peer_id: str
    display_name: str = ""
    role: Literal["host", "guest"] = "guest"
    hear_language: str = "en"
    voice: str = "auto"
    profile_id: str = "default_client_call"
    ducking_enabled: bool = False
    ducking_gain: float = Field(default=0.0, ge=0.0, le=1.0)
    speaking_language_hint: str = "auto"


@dataclass
class RoomState:
    """In-memory state for a single 2-peer room."""

    room_id: str
    generation: int = 0
    host_token: str | None = None
    default_host_hear_language: str = "ur"
    default_guest_hear_language: str = "en"
    room_profile_id: str = "default_client_call"
    room_voice: str = "auto"
    room_vad_silence_duration_ms: int | None = None
    room_ducking_enabled: bool = False
    room_ducking_gain: float = 0.0
    host_configured: bool = False

    peers: dict[str, PeerConfig] = field(default_factory=dict)
    pending_peers: dict[str, tuple[PeerConfig, float]] = field(default_factory=dict)
    sessions: dict[tuple[str, str], TranslatorSession] = field(default_factory=dict)
    session_locks: dict[tuple[str, str], asyncio.Lock] = field(default_factory=dict)
    outbound_buffers: dict[str, BoundedAudioRingBuffer] = field(default_factory=dict)
    duck_buffers: dict[str, bytearray] = field(default_factory=dict)
    duck_carry: dict[str, bytes] = field(default_factory=dict)
    duck_resamplers: dict[str, StatefulResampler] = field(default_factory=dict)
    preroll_buffers: dict[tuple[str, str], deque[bytes]] = field(default_factory=dict)
    passthrough_resamplers: dict[tuple[str, str], StatefulResampler] = field(default_factory=dict)
    speech_streak: dict[str, int] = field(default_factory=dict)
    transport: RoomTransport | None = None
    active_speaker_id: str | None = None
    active_speaker_until: float = 0.0
    last_swap_mode: str | None = None
    pop_counters: dict[str, int] = field(default_factory=dict)
    prewarm_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    swap_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    caption_tasks: set[asyncio.Task[Any]] = field(default_factory=set)
    last_errors: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    reconnect_after: dict[tuple[str, str], float] = field(default_factory=dict)
    last_error_key_ts: dict[tuple[str, str, str], float] = field(default_factory=dict)
    last_idle_check_ts: float = 0.0


class RoomManager:
    """Coordinates bidirectional A<->B translation sessions, Host controls, and audio buffers."""

    def __init__(
        self,
        settings: Settings,
        profile_store: ProfileStore,
        telemetry: TelemetryStore,
        driver_factory: DriverFactory | None = None,
        *,
        speech_rms_threshold: float | None = None,
        speaker_hold_seconds: float = 1.2,
        speech_onset_frames: int = 2,
        pending_peer_ttl_seconds: float = 120.0,
        idle_check_interval_seconds: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.profile_store = profile_store
        self.telemetry = telemetry
        self._driver_factory: DriverFactory = driver_factory or (
            lambda: GeminiLiveDriver(api_key=settings.gemini_api_key)
        )
        self.speech_rms_threshold = (
            float(speech_rms_threshold)
            if speech_rms_threshold is not None
            else float(settings.speech_rms_threshold)
        )
        self.speaker_hold_seconds = speaker_hold_seconds
        self.speech_onset_frames = max(1, int(speech_onset_frames))
        self.pending_peer_ttl_seconds = pending_peer_ttl_seconds
        self.idle_check_interval_seconds = idle_check_interval_seconds
        self._clock = clock
        self._rooms: dict[str, RoomState] = {}

    @property
    def active_room_count(self) -> int:
        return len(self._rooms)

    def get_or_create_room(self, room_id: str) -> RoomState:
        room = self._rooms.get(room_id)
        if room is None:
            if len(self._rooms) >= self.settings.max_rooms:
                raise RuntimeError(f"Maximum room limit ({self.settings.max_rooms}) reached.")
            room = RoomState(
                room_id=room_id,
                room_ducking_gain=float(self.settings.default_ducking_level),
                room_ducking_enabled=float(self.settings.default_ducking_level) > 0.0,
            )
            self._rooms[room_id] = room
        return room

    def get_host_token(self, room_id: str) -> str | None:
        room = self._rooms.get(room_id)
        return room.host_token if room is not None else None

    def attach_transport(self, room_id: str, transport: RoomTransport) -> None:
        room = self.get_or_create_room(room_id)
        room.transport = transport

    def detach_transport(self, room_id: str, transport: RoomTransport | None = None) -> None:
        room = self._rooms.get(room_id)
        if room is None:
            return
        if transport is None or room.transport is transport:
            room.transport = None

    def _direction_lock(self, room: RoomState, key: tuple[str, str]) -> asyncio.Lock:
        lock = room.session_locks.get(key)
        if lock is None:
            lock = asyncio.Lock()
            room.session_locks[key] = lock
        return lock

    def _ensure_outbound_buffer(self, room: RoomState, peer_id: str) -> BoundedAudioRingBuffer:
        buf = room.outbound_buffers.get(peer_id)
        if buf is None:
            buf = BoundedAudioRingBuffer(
                sample_rate=self.settings.output_sample_rate,
                frame_ms=self.settings.frame_ms,
                prebuffer_ms=self.settings.prebuffer_ms,
                max_buffer_ms=self.settings.max_buffer_ms,
            )
            room.outbound_buffers[peer_id] = buf
        return buf

    def _input_frame_bytes(self) -> int:
        return int(round(self.settings.input_sample_rate * self.settings.frame_ms / 1000.0)) * 2

    def _ensure_duck_buffer(self, room: RoomState, peer_id: str) -> bytearray:
        buf = room.duck_buffers.get(peer_id)
        if buf is None:
            buf = bytearray()
            room.duck_buffers[peer_id] = buf
        return buf

    def _clear_duck_state(self, room: RoomState, peer_id: str) -> None:
        buf = room.duck_buffers.get(peer_id)
        if buf is not None:
            buf.clear()
        room.duck_carry.pop(peer_id, None)
        res = room.duck_resamplers.get(peer_id)
        if res is not None:
            res.reset()

    def _push_duck_audio(
        self,
        room: RoomState,
        target_peer_id: str,
        pcm_16k: bytes,
        *,
        is_speech: bool,
    ) -> None:
        """Append noise-gated raw 16kHz int16 PCM (with odd-byte carry & 3ms fade)."""
        if not is_speech:
            return
        carry = room.duck_carry.get(target_peer_id, b"")
        chunk = carry + pcm_16k
        if len(chunk) & 1:
            room.duck_carry[target_peer_id] = chunk[-1:]
            chunk = chunk[:-1]
        else:
            room.duck_carry[target_peer_id] = b""
        if not chunk:
            return
        # Apply gentle 3 ms edge fade (48 samples @ 16kHz) so gated raw voice never pops.
        gated = apply_fade_int16(chunk, fade_in_samples=24, fade_out_samples=24)
        buf = self._ensure_duck_buffer(room, target_peer_id)
        buf.extend(gated)
        max_bytes = self._input_frame_bytes() * 20
        if len(buf) > max_bytes:
            excess = len(buf) - max_bytes
            if excess & 1:
                excess += 1
            del buf[:excess]

    def _pop_duck_frame(self, room: RoomState, target_peer_id: str) -> bytes:
        buf = room.duck_buffers.get(target_peer_id)
        if not buf:
            return b""
        frame_bytes = self._input_frame_bytes()
        if len(buf) < frame_bytes:
            return b""
        out = bytes(buf[:frame_bytes])
        del buf[:frame_bytes]
        return out

    def _ensure_preroll(self, room: RoomState, key: tuple[str, str]) -> deque[bytes]:
        dq = room.preroll_buffers.get(key)
        if dq is None:
            dq = deque(maxlen=15)
            room.preroll_buffers[key] = dq
        return dq

    def _purge_expired_pending(self, room: RoomState) -> None:
        if not room.pending_peers:
            return
        now = self._clock()
        expired = [
            pid
            for pid, (_, ts) in room.pending_peers.items()
            if (now - ts) >= self.pending_peer_ttl_seconds
        ]
        for pid in expired:
            room.pending_peers.pop(pid, None)

    def _latest_status_alert(self, room: RoomState) -> dict[str, Any] | None:
        if not room.last_errors:
            return None
        return max(room.last_errors.values(), key=lambda e: e.get("ts", 0.0))

    def _apply_role_defaults(self, room: RoomState, config: PeerConfig) -> PeerConfig:
        if config.role == "host":
            if room.host_token is None:
                room.host_token = secrets.token_urlsafe(16)
            return config
        # Guest inherits Host's configured room defaults when available.
        if room.host_configured:
            return config.model_copy(
                update={
                    "hear_language": room.default_guest_hear_language,
                    "profile_id": room.room_profile_id,
                    "voice": room.room_voice,
                    "ducking_enabled": room.room_ducking_enabled,
                    "ducking_gain": room.room_ducking_gain,
                }
            )
        return config

    def stage_peer(self, room_id: str, config: PeerConfig) -> PeerConfig:
        """Stage a peer config from `/api/token` without activating routing yet."""
        room = self.get_or_create_room(room_id)
        self._purge_expired_pending(room)
        config = self._apply_role_defaults(room, config)
        if config.peer_id in room.peers:
            room.peers[config.peer_id] = config
            room.pending_peers.pop(config.peer_id, None)
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return config
            task = loop.create_task(
                self.update_peer_config(room_id, config.peer_id, config.model_dump())
            )
            room.swap_tasks.add(task)
            task.add_done_callback(room.swap_tasks.discard)
            return config
        if (
            config.peer_id not in room.pending_peers
            and len(room.pending_peers) >= self.settings.max_pending_per_room
        ):
            oldest_id = min(room.pending_peers, key=lambda k: room.pending_peers[k][1])
            room.pending_peers.pop(oldest_id, None)
        room.pending_peers[config.peer_id] = (config, self._clock())
        return config

    def mark_peer_connected(
        self,
        room_id: str,
        peer_id: str,
        display_name: str = "",
    ) -> PeerConfig:
        """Promote a pending peer into active `room.peers` when LiveKit confirms join."""
        room = self.get_or_create_room(room_id)
        self._purge_expired_pending(room)
        pending_entry = room.pending_peers.pop(peer_id, None)
        if pending_entry is not None:
            cfg = pending_entry[0]
            if display_name and not cfg.display_name:
                cfg = cfg.model_copy(update={"display_name": display_name})
        elif peer_id in room.peers:
            cfg = room.peers[peer_id]
            if display_name and not cfg.display_name:
                cfg = cfg.model_copy(update={"display_name": display_name})
        else:
            cfg = PeerConfig(peer_id=peer_id, display_name=display_name)
        return self.register_peer(room_id, cfg)

    def register_peer(self, room_id: str, config: PeerConfig) -> PeerConfig:
        """Register or refresh an active peer in a room."""
        room = self.get_or_create_room(room_id)
        self._purge_expired_pending(room)
        config = self._apply_role_defaults(room, config)
        if config.peer_id not in room.peers and len(room.peers) >= self.settings.max_peers_per_room:
            logger.warning(
                "Room %s rejected peer %s: max_peers_per_room=%d reached.",
                room_id,
                config.peer_id,
                self.settings.max_peers_per_room,
            )
            raise RuntimeError(f"Room '{room_id}' is full (max {self.settings.max_peers_per_room} peers).")
        room.pending_peers.pop(config.peer_id, None)
        room.peers[config.peer_id] = config
        self._ensure_outbound_buffer(room, config.peer_id)
        self._ensure_duck_buffer(room, config.peer_id)
        if (
            self.settings.prewarm_sessions
            and self.settings.duplex_mode == "full_duplex"
            and len(room.peers) == 2
            and not self.is_concrete_same_language(room_id)
        ):
            self._schedule_prewarm(room)
        return config

    def _schedule_prewarm(self, room: RoomState) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self.prewarm_room(room.room_id), name=f"prewarm-{room.room_id}")
        room.prewarm_tasks.add(task)
        task.add_done_callback(room.prewarm_tasks.discard)

    async def _cancel_and_await_tasks(self, tasks: set[asyncio.Task[Any]]) -> None:
        current = asyncio.current_task()
        to_await = [t for t in list(tasks) if t is not current]
        tasks.clear()
        for t in to_await:
            if not t.done():
                t.cancel()
        if to_await:
            await asyncio.gather(*to_await, return_exceptions=True)

    async def prewarm_room(self, room_id: str) -> int:
        """Pre-connect both A->B and B->A sessions in parallel for a 2-peer room."""
        room = self._rooms.get(room_id)
        if room is None or len(room.peers) != 2:
            return 0
        if self.is_concrete_same_language(room_id):
            return 0
        peer_ids = list(room.peers.keys())
        pairs = ((peer_ids[0], peer_ids[1]), (peer_ids[1], peer_ids[0]))

        async def _warm_one(sender_id: str, target_id: str) -> int:
            key = (sender_id, target_id)
            if sender_id not in room.peers or target_id not in room.peers:
                return 0
            existing = room.sessions.get(key)
            if existing is not None and existing.is_running:
                return 0
            try:
                sess = await self._swap_session(room, sender_id, target_id, reason="prewarm")
                return 1 if sess is not None else 0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._handle_session_error(room, sender_id, target_id, str(exc))
                return 0

        results = await asyncio.gather(*(_warm_one(s, t) for s, t in pairs))
        return sum(results)

    async def unregister_peer(self, room_id: str, peer_id: str) -> None:
        """Remove a peer, cancel its tasks, prune metadata, and close its sessions."""
        room = self._rooms.get(room_id)
        if room is None:
            return
        room.peers.pop(peer_id, None)
        room.pending_peers.pop(peer_id, None)
        room.outbound_buffers.pop(peer_id, None)
        room.pop_counters.pop(peer_id, None)
        room.speech_streak.pop(peer_id, None)
        self._clear_duck_state(room, peer_id)
        room.duck_buffers.pop(peer_id, None)
        room.duck_resamplers.pop(peer_id, None)
        for other_id in list(room.duck_buffers.keys()):
            self._clear_duck_state(room, other_id)
        if room.active_speaker_id == peer_id:
            room.active_speaker_id = None
            room.active_speaker_until = 0.0

        for key in [k for k in list(room.reconnect_after.keys()) if peer_id in k]:
            room.reconnect_after.pop(key, None)
        for key in [k for k in list(room.last_errors.keys()) if peer_id in k]:
            room.last_errors.pop(key, None)
        for key in [k for k in list(room.last_error_key_ts.keys()) if peer_id in (k[0], k[1])]:
            room.last_error_key_ts.pop(key, None)
        for key in [k for k in list(room.preroll_buffers.keys()) if peer_id in k]:
            room.preroll_buffers.pop(key, None)
        for key in [k for k in list(room.passthrough_resamplers.keys()) if peer_id in k]:
            room.passthrough_resamplers.pop(key, None)

        to_close = [key for key in list(room.sessions.keys()) if peer_id in key]
        for key in to_close:
            session = room.sessions.pop(key, None)
            if session is not None:
                await session.close()
            room.session_locks.pop(key, None)

        self._purge_expired_pending(room)
        if not room.peers and not room.pending_peers:
            await self._cancel_and_await_tasks(room.prewarm_tasks)
            await self._cancel_and_await_tasks(room.swap_tasks)
            await self._cancel_and_await_tasks(room.caption_tasks)
            self._rooms.pop(room_id, None)
            return

        if len(room.peers) == 2:
            if self.is_concrete_same_language(room_id):
                await self._close_all_room_sessions(room)
                for buf in room.outbound_buffers.values():
                    buf.clear()
            elif self.settings.prewarm_sessions and self.settings.duplex_mode == "full_duplex":
                self._schedule_prewarm(room)

        if room.transport is not None:
            try:
                await room.transport.send_control_state(self.get_room_state(room_id))
            except Exception:
                pass

    async def _close_all_room_sessions(self, room: RoomState) -> None:
        for key in list(room.sessions.keys()):
            session = room.sessions.pop(key, None)
            if session is not None:
                try:
                    await session.close()
                except Exception:
                    pass

    async def update_room_controls(self, room_id: str, updates: dict[str, Any]) -> dict[str, Any]:
        """Host master controls updating room defaults, both peers, VAD speed, and mix %."""
        room = self.get_or_create_room(room_id)
        room.host_configured = True
        swap_all = False

        if "host_hear_language" in updates and updates["host_hear_language"] is not None:
            lang = str(updates["host_hear_language"]).strip().lower()
            if not lang or lang == "auto":
                raise ValueError("host_hear_language must be a concrete language code, not 'auto'.")
            if lang != room.default_host_hear_language:
                swap_all = True
            room.default_host_hear_language = lang
            for pid, cfg in list(room.peers.items()):
                if cfg.role == "host":
                    room.peers[pid] = cfg.model_copy(update={"hear_language": lang})
            for pid, (cfg, ts) in list(room.pending_peers.items()):
                if cfg.role == "host":
                    room.pending_peers[pid] = (cfg.model_copy(update={"hear_language": lang}), ts)

        if "guest_hear_language" in updates and updates["guest_hear_language"] is not None:
            lang = str(updates["guest_hear_language"]).strip().lower()
            if not lang or lang == "auto":
                raise ValueError("guest_hear_language must be a concrete language code, not 'auto'.")
            if lang != room.default_guest_hear_language:
                swap_all = True
            room.default_guest_hear_language = lang
            for pid, cfg in list(room.peers.items()):
                if cfg.role == "guest":
                    room.peers[pid] = cfg.model_copy(update={"hear_language": lang})
            for pid, (cfg, ts) in list(room.pending_peers.items()):
                if cfg.role == "guest":
                    room.pending_peers[pid] = (cfg.model_copy(update={"hear_language": lang}), ts)

        if "profile_id" in updates and updates["profile_id"] is not None:
            prof = str(updates["profile_id"]).strip()
            if prof != room.room_profile_id:
                swap_all = True
            room.room_profile_id = prof
            for pid, cfg in list(room.peers.items()):
                room.peers[pid] = cfg.model_copy(update={"profile_id": prof})
            for pid, (cfg, ts) in list(room.pending_peers.items()):
                room.pending_peers[pid] = (cfg.model_copy(update={"profile_id": prof}), ts)

        if "voice" in updates and updates["voice"] is not None:
            voice = str(updates["voice"]).strip()
            if voice != room.room_voice:
                swap_all = True
            room.room_voice = voice
            for pid, cfg in list(room.peers.items()):
                room.peers[pid] = cfg.model_copy(update={"voice": voice})
            for pid, (cfg, ts) in list(room.pending_peers.items()):
                room.pending_peers[pid] = (cfg.model_copy(update={"voice": voice}), ts)

        if "vad_silence_duration_ms" in updates and updates["vad_silence_duration_ms"] is not None:
            vad_ms = int(updates["vad_silence_duration_ms"])
            if vad_ms < 100 or vad_ms > 2000:
                raise ValueError("vad_silence_duration_ms must be between 100 and 2000.")
            if vad_ms != room.room_vad_silence_duration_ms:
                swap_all = True
            room.room_vad_silence_duration_ms = vad_ms

        ducking_changed = False
        if "ducking_gain" in updates and updates["ducking_gain"] is not None:
            gain = max(0.0, min(0.5, float(updates["ducking_gain"])))
            room.room_ducking_gain = gain
            if "ducking_enabled" not in updates or updates["ducking_enabled"] is None:
                room.room_ducking_enabled = gain > 0.0
            ducking_changed = True
        if "ducking_enabled" in updates and updates["ducking_enabled"] is not None:
            enabled = bool(updates["ducking_enabled"])
            room.room_ducking_enabled = enabled
            if not enabled:
                room.room_ducking_gain = 0.0
            ducking_changed = True

        if ducking_changed:
            for pid, cfg in list(room.peers.items()):
                room.peers[pid] = cfg.model_copy(
                    update={
                        "ducking_enabled": room.room_ducking_enabled,
                        "ducking_gain": room.room_ducking_gain,
                    }
                )
                if not room.room_ducking_enabled:
                    self._clear_duck_state(room, pid)
                if room.transport is not None:
                    try:
                        await room.transport.set_ducking(
                            pid,
                            room.room_ducking_enabled,
                            room.room_ducking_gain,
                        )
                    except Exception:
                        pass
            for pid, (cfg, ts) in list(room.pending_peers.items()):
                room.pending_peers[pid] = (
                    cfg.model_copy(
                        update={
                            "ducking_enabled": room.room_ducking_enabled,
                            "ducking_gain": room.room_ducking_gain,
                        }
                    ),
                    ts,
                )

        if swap_all:
            # Clear terminal 1007 cooldowns on explicit Host update
            for key, err in list(room.last_errors.items()):
                if err.get("code") == "invalid_config_1007":
                    room.reconnect_after.pop(key, None)

            if self.is_concrete_same_language(room_id):
                await self._close_all_room_sessions(room)
                for buf in room.outbound_buffers.values():
                    buf.clear()
                for pid in list(room.duck_buffers.keys()):
                    self._clear_duck_state(room, pid)
            else:
                for sender_id, target_id in list(room.sessions.keys()):
                    try:
                        await self._swap_session(room, sender_id, target_id, reason="host_controls")
                    except Exception as exc:
                        await self._handle_session_error(room, sender_id, target_id, str(exc))

        state = self.get_room_state(room_id)
        if room.transport is not None:
            try:
                await room.transport.send_control_state(state)
            except Exception:
                pass
        return state

    async def update_peer_config(
        self,
        room_id: str,
        peer_id: str,
        updates: dict[str, Any],
    ) -> dict[str, Any]:
        """Update peer preferences mid-call (supports active and pending peers)."""
        room = self._rooms.get(room_id)
        if room is None:
            raise KeyError(f"Room '{room_id}' not found.")
        self._purge_expired_pending(room)
        is_active = peer_id in room.peers
        existing = room.peers.get(peer_id)
        if existing is None:
            pending_entry = room.pending_peers.get(peer_id)
            if pending_entry is not None:
                existing = pending_entry[0]
        if existing is None:
            raise KeyError(f"Peer '{peer_id}' not found in room '{room_id}'.")

        if "hear_language" in updates and updates["hear_language"] is not None:
            lang = str(updates["hear_language"]).strip().lower()
            if not lang or lang == "auto":
                raise ValueError("hear_language must be a concrete language code, not 'auto'.")
            updates = {**updates, "hear_language": lang}

        allowed = {
            "display_name",
            "hear_language",
            "voice",
            "profile_id",
            "ducking_enabled",
            "ducking_gain",
            "speaking_language_hint",
        }
        filtered = {k: v for k, v in updates.items() if k in allowed and v is not None}
        merged = PeerConfig.model_validate({**existing.model_dump(), **filtered})
        if is_active:
            room.peers[peer_id] = merged
        else:
            room.pending_peers[peer_id] = (merged, self._clock())

        swap_needed = is_active and (
            merged.hear_language != existing.hear_language
            or merged.voice != existing.voice
            or merged.profile_id != existing.profile_id
        )
        ducking_changed = is_active and (
            merged.ducking_enabled != existing.ducking_enabled
            or merged.ducking_gain != existing.ducking_gain
        )

        if ducking_changed and not merged.ducking_enabled:
            self._clear_duck_state(room, peer_id)

        if swap_needed:
            for key in [k for k in list(room.reconnect_after.keys()) if k[1] == peer_id]:
                last_err = room.last_errors.get(key)
                if last_err and last_err.get("code") == "invalid_config_1007":
                    room.reconnect_after.pop(key, None)

            if self.is_concrete_same_language(room_id):
                await self._close_all_room_sessions(room)
                for buf in room.outbound_buffers.values():
                    buf.clear()
                for pid in list(room.duck_buffers.keys()):
                    self._clear_duck_state(room, pid)
            else:
                keys_to_swap = [key for key in list(room.sessions.keys()) if key[1] == peer_id]
                for sender_id, target_id in keys_to_swap:
                    try:
                        await self._swap_session(room, sender_id, target_id, reason="config_update")
                    except Exception as exc:
                        await self._handle_session_error(room, sender_id, target_id, str(exc))

        if ducking_changed and room.transport is not None:
            try:
                await room.transport.set_ducking(
                    peer_id,
                    merged.ducking_enabled,
                    merged.ducking_gain,
                )
            except Exception:
                pass

        state = self.get_room_state(room_id)
        if room.transport is not None:
            try:
                await room.transport.send_control_state(state)
            except Exception:
                pass
        return state

    def is_concrete_same_language(self, room_id: str) -> bool:
        """True ONLY when exactly 2 active peers pick the same non-'auto' hear_language."""
        room = self._rooms.get(room_id)
        if room is None or len(room.peers) != 2:
            return False
        langs = [(p.hear_language or "").strip().lower() for p in room.peers.values()]
        if not langs[0] or not langs[1]:
            return False
        if langs[0] == "auto" or langs[1] == "auto":
            return False
        return langs[0] == langs[1]

    def _opposite_peer_id(self, room: RoomState, sender_peer_id: str) -> str | None:
        for pid in room.peers:
            if pid != sender_peer_id:
                return pid
        return None

    def get_room_state(self, room_id: str) -> dict[str, Any]:
        """Return public room snapshot (NEVER exposes `host_token`)."""
        room = self._rooms.get(room_id)
        if room is None:
            return {
                "room_id": room_id,
                "peers": {},
                "pending_peer_ids": [],
                "passthrough": False,
                "duplex_mode": self.settings.duplex_mode,
                "swap_mode": self.settings.swap_mode,
                "active_speaker_id": None,
                "active_sessions": [],
                "status_alert": None,
                "default_host_hear_language": "ur",
                "default_guest_hear_language": "en",
                "profile_id": "default_client_call",
                "voice": "auto",
                "vad_silence_duration_ms": self.settings.vad_silence_duration_ms,
                "ducking_enabled": float(self.settings.default_ducking_level) > 0.0,
                "ducking_gain": float(self.settings.default_ducking_level),
            }
        self._purge_expired_pending(room)
        return {
            "room_id": room.room_id,
            "peers": {pid: p.model_dump() for pid, p in room.peers.items()},
            "pending_peer_ids": list(room.pending_peers.keys()),
            "passthrough": self.is_concrete_same_language(room_id),
            "duplex_mode": self.settings.duplex_mode,
            "swap_mode": self.settings.swap_mode,
            "last_swap_mode": room.last_swap_mode,
            "active_speaker_id": room.active_speaker_id,
            "status_alert": self._latest_status_alert(room),
            "default_host_hear_language": room.default_host_hear_language,
            "default_guest_hear_language": room.default_guest_hear_language,
            "profile_id": room.room_profile_id,
            "voice": room.room_voice,
            "vad_silence_duration_ms": (
                room.room_vad_silence_duration_ms
                if room.room_vad_silence_duration_ms is not None
                else self.settings.vad_silence_duration_ms
            ),
            "ducking_enabled": room.room_ducking_enabled,
            "ducking_gain": room.room_ducking_gain,
            "active_sessions": [
                {
                    "sender_peer_id": s_id,
                    "target_peer_id": t_id,
                    "target_lang": sess.target_lang,
                    "voice": sess.voice_name or "auto",
                    "running": sess.is_running,
                }
                for (s_id, t_id), sess in room.sessions.items()
            ],
            "buffers": {
                pid: {
                    "buffered_ms": buf.buffered_ms,
                    "underruns": buf.underrun_count,
                    "dropped_bytes": buf.dropped_count,
                }
                for pid, buf in room.outbound_buffers.items()
            },
        }

    async def _emit_status(self, room: RoomState, payload: dict[str, Any]) -> None:
        transport = room.transport
        if transport is None:
            return
        send_status = getattr(transport, "send_status", None)
        if send_status is None:
            return
        try:
            await send_status(payload)
        except Exception as exc:
            logger.debug("Ignoring send_status transport error: %s", type(exc).__name__)

    async def _emit_caption_bg(self, room: RoomState, payload: dict[str, Any]) -> None:
        transport = room.transport
        if transport is None:
            return
        try:
            await transport.send_caption(payload)
        except Exception as exc:
            logger.debug("Ignoring send_caption transport error: %s", type(exc).__name__)

    async def _handle_session_error(
        self,
        room: RoomState,
        sender_id: str,
        target_id: str,
        raw_msg: str,
    ) -> dict[str, Any]:
        safe_raw = sanitize_error_message(raw_msg)
        code, rate_limited, user_msg = classify_gemini_error(safe_raw)
        now = self._clock()
        key = (sender_id, target_id)

        if code == "rate_limit_429":
            cooldown = 15.0
            action = "check_quota"
            severity = "error"
        elif code == "invalid_config_1007":
            cooldown = 30.0
            action = "stopped"
            severity = "error"
        elif code == "idle_1008":
            cooldown = 0.0
            action = "reconnecting"
            severity = "warning"
        else:
            cooldown = 2.0
            action = "reconnecting"
            severity = "warning"

        room.reconnect_after[key] = now + cooldown
        dedupe_key = (sender_id, target_id, code)
        last_ts = room.last_error_key_ts.get(dedupe_key)
        is_duplicate = last_ts is not None and (now - last_ts) < 1.0
        room.last_error_key_ts[dedupe_key] = now

        payload: dict[str, Any] = {
            "type": "gemini_error",
            "severity": severity,
            "code": code,
            "rate_limited": rate_limited,
            "room_id": room.room_id,
            "sender_peer_id": sender_id,
            "target_peer_id": target_id,
            "message": user_msg,
            "action": action,
            "ts": round(time.time(), 4),
        }
        room.last_errors[key] = payload

        if not is_duplicate:
            self.telemetry.record_error(
                safe_raw,
                room_id=room.room_id,
                sender_peer_id=sender_id,
                target_peer_id=target_id,
                code=code,
                rate_limited=rate_limited,
            )
            await self._emit_status(room, payload)
        return payload

    async def _emit_recovered(
        self,
        room: RoomState,
        sender_id: str,
        target_id: str,
    ) -> None:
        key = (sender_id, target_id)
        had_issue = key in room.last_errors or key in room.reconnect_after
        room.reconnect_after.pop(key, None)
        room.last_errors.pop(key, None)
        if not had_issue:
            return
        await self._emit_status(
            room,
            {
                "type": "gemini_recovered",
                "room_id": room.room_id,
                "sender_peer_id": sender_id,
                "target_peer_id": target_id,
                "message": "Translation reconnected.",
                "ts": round(time.time(), 4),
            },
        )

    def _build_session(self, room: RoomState, sender_id: str, target_id: str) -> TranslatorSession:
        target_peer = room.peers[target_id]
        target_lang = (target_peer.hear_language or "en").strip().lower()
        if target_lang == "auto":
            target_lang = "en"
        voice_name = target_peer.voice if target_peer.voice and target_peer.voice != "auto" else None
        system_instruction = self.profile_store.build_system_instruction(
            target_peer.profile_id,
            target_lang,
        )
        vad_silence_ms = (
            room.room_vad_silence_duration_ms
            if room.room_vad_silence_duration_ms is not None
            else self.settings.vad_silence_duration_ms
        )
        key = (sender_id, target_id)
        session_ref: list[TranslatorSession | None] = [None]

        async def _on_output(out: TranslationOutput) -> None:
            current = room.sessions.get(key)
            if session_ref[0] is not None and current is not session_ref[0]:
                return
            if out.ttfa_ms is not None:
                self.telemetry.record_ttfa(
                    out.ttfa_ms,
                    room_id=room.room_id,
                    sender_peer_id=sender_id,
                    target_peer_id=target_id,
                )
            if out.interrupted:
                buf = room.outbound_buffers.get(target_id)
                if buf is not None:
                    buf.clear()
                transport = room.transport
                clear_fn = getattr(transport, "clear_outbound_audio", None) if transport is not None else None
                if clear_fn is not None:
                    try:
                        await clear_fn(target_id)
                    except Exception:
                        pass
            if out.audio_24k:
                buf = self._ensure_outbound_buffer(room, target_id)
                dropped = buf.push(out.audio_24k)
                if dropped:
                    self.telemetry.record_dropped_bytes(
                        dropped,
                        room_id=room.room_id,
                        target_peer_id=target_id,
                    )
            if out.input_transcript or out.output_transcript:
                self.telemetry.record_caption(
                    room_id=room.room_id,
                    sender_peer_id=sender_id,
                    target_peer_id=target_id,
                    input_text=out.input_transcript,
                    output_text=out.output_transcript,
                )
                if room.transport is not None:
                    payload = {
                        "room_id": room.room_id,
                        "sender_peer_id": sender_id,
                        "target_peer_id": target_id,
                        "input_text": out.input_transcript or "",
                        "output_text": out.output_transcript or "",
                        "target_lang": target_lang,
                    }
                    task = asyncio.create_task(self._emit_caption_bg(room, payload))
                    room.caption_tasks.add(task)
                    task.add_done_callback(room.caption_tasks.discard)
            if out.go_away:
                task = asyncio.create_task(
                    self._swap_session(room, sender_id, target_id, reason="go_away")
                )
                room.swap_tasks.add(task)
                task.add_done_callback(room.swap_tasks.discard)

        async def _on_error(msg: str, rate_limited: bool) -> None:
            current = room.sessions.get(key)
            if session_ref[0] is not None and current is not session_ref[0]:
                return
            await self._handle_session_error(room, sender_id, target_id, msg)

        sess = TranslatorSession(
            session_id=f"{room.room_id}:{sender_id}->{target_id}",
            model=self.settings.gemini_model,
            target_lang=target_lang,
            echo_target_language=self.settings.echo_target_language,
            voice_name=voice_name,
            system_instruction=system_instruction,
            driver=self._driver_factory(),
            on_output=_on_output,
            on_error=_on_error,
            auto_reconnect=False,
            silence_rms_threshold=self.settings.gemini_silence_rms_threshold,
            speech_rms_threshold=self.speech_rms_threshold,
            vad_start_sensitivity=self.settings.vad_start_sensitivity,
            vad_end_sensitivity=self.settings.vad_end_sensitivity,
            vad_prefix_padding_ms=self.settings.vad_prefix_padding_ms,
            vad_silence_duration_ms=vad_silence_ms,
            clock=self._clock,
        )
        session_ref[0] = sess
        return sess

    async def _swap_session(
        self,
        room: RoomState,
        sender_id: str,
        target_id: str,
        *,
        reason: str,
    ) -> TranslatorSession | None:
        key = (sender_id, target_id)
        gen = room.generation
        async with self._direction_lock(room, key):
            if (
                self._rooms.get(room.room_id) is not room
                or room.generation != gen
                or sender_id not in room.peers
                or target_id not in room.peers
                or self.is_concrete_same_language(room.room_id)
            ):
                return None

            old_session = room.sessions.get(key)
            if reason in ("prewarm", "speech_onset") and old_session is not None and old_session.is_running:
                return old_session

            mode = self.settings.swap_mode
            if mode == "blue_green" and old_session is not None and old_session.is_running:
                candidate = self._build_session(room, sender_id, target_id)
                try:
                    await candidate.start()
                except BaseException as exc:
                    await candidate.close()
                    if isinstance(exc, asyncio.CancelledError):
                        raise
                    if is_rate_limit_error(exc):
                        room.last_swap_mode = "hard_swap"
                        self.telemetry.record_swap(
                            mode="hard_swap",
                            reason=f"{reason}_fallback_429",
                            room_id=room.room_id,
                        )
                        await self._handle_session_error(room, sender_id, target_id, str(exc))
                        return old_session
                    self.telemetry.record_error(
                        f"blue_green start failed: {exc}",
                        room_id=room.room_id,
                    )
                    raise

                if (
                    self._rooms.get(room.room_id) is not room
                    or room.generation != gen
                    or sender_id not in room.peers
                    or target_id not in room.peers
                    or self.is_concrete_same_language(room.room_id)
                ):
                    await candidate.close()
                    return None

                room.sessions[key] = candidate
                room.last_swap_mode = "blue_green"
                self.telemetry.record_swap(
                    mode="blue_green",
                    reason=reason,
                    room_id=room.room_id,
                    sender_peer_id=sender_id,
                    target_peer_id=target_id,
                )
                await old_session.close()
                await self._emit_recovered(room, sender_id, target_id)
                return candidate

            if old_session is not None:
                room.sessions.pop(key, None)
                await old_session.close()

            new_session = self._build_session(room, sender_id, target_id)
            try:
                await new_session.start()
            except BaseException:
                await new_session.close()
                raise

            if (
                self._rooms.get(room.room_id) is not room
                or room.generation != gen
                or sender_id not in room.peers
                or target_id not in room.peers
                or self.is_concrete_same_language(room.room_id)
            ):
                await new_session.close()
                return None

            room.sessions[key] = new_session
            room.last_swap_mode = "hard_swap"
            self.telemetry.record_swap(
                mode="hard_swap",
                reason=reason,
                room_id=room.room_id,
                sender_peer_id=sender_id,
                target_peer_id=target_id,
            )
            await self._emit_recovered(room, sender_id, target_id)
            return new_session

    async def close_idle_sessions(self, room_id: str | None = None) -> int:
        """Close sessions idle past `idle_close_seconds` (before Gemini's 120s WS 1008)."""
        rooms = (
            [self._rooms[room_id]]
            if room_id is not None and room_id in self._rooms
            else list(self._rooms.values())
        )
        closed = 0
        for room in rooms:
            for key, session in list(room.sessions.items()):
                if session.is_idle(self.settings.idle_close_seconds) or session.needs_rotation(
                    self.settings.max_session_seconds
                ):
                    if room.sessions.get(key) is session:
                        room.sessions.pop(key, None)
                    await session.close()
                    closed += 1
                    if room.active_speaker_id == key[0]:
                        room.active_speaker_id = None
                        room.active_speaker_until = 0.0
        return closed

    async def _send_or_recover(
        self,
        room: RoomState,
        sender_peer_id: str,
        target_peer_id: str,
        pcm_16k: bytes,
        *,
        is_speech: bool,
    ) -> None:
        key = (sender_peer_id, target_peer_id)
        session = room.sessions.get(key)
        now = self._clock()

        if session is None or not session.is_running:
            if session is not None and room.sessions.get(key) is session:
                room.sessions.pop(key, None)
                try:
                    await session.close()
                except Exception:
                    pass
            wait_until = room.reconnect_after.get(key, 0.0)
            if now < wait_until:
                return
            preroll = self._ensure_preroll(room, key)
            preroll.append(pcm_16k)
            try:
                session = await self._swap_session(
                    room,
                    sender_peer_id,
                    target_peer_id,
                    reason="speech_onset",
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self._handle_session_error(room, sender_peer_id, target_peer_id, str(exc))
                return
            if session is None:
                return
            frames = list(preroll)
            preroll.clear()
            for chunk in frames:
                sent = await session.send_audio(chunk, is_speech=is_speech)
                if not sent and not session.is_running:
                    if room.sessions.get(key) is session:
                        room.sessions.pop(key, None)
                        try:
                            await session.close()
                        except Exception:
                            pass
                    return
            return

        sent = await session.send_audio(pcm_16k, is_speech=is_speech)
        if not sent and not session.is_running:
            if room.sessions.get(key) is session:
                room.sessions.pop(key, None)
                try:
                    await session.close()
                except Exception:
                    pass

    async def ingest_peer_audio(
        self,
        room_id: str,
        sender_peer_id: str,
        pcm_16k: bytes,
    ) -> None:
        """Ingest 16kHz mono int16 PCM from a sender and route strictly to the opposite peer."""
        if not pcm_16k:
            return
        room = self._rooms.get(room_id)
        if room is None or sender_peer_id not in room.peers:
            return
        target_peer_id = self._opposite_peer_id(room, sender_peer_id)
        if target_peer_id is None:
            return

        # Concrete same-language passthrough: skip duck buffer to prevent 1.12x clipping.
        if self.is_concrete_same_language(room_id):
            key = (sender_peer_id, target_peer_id)
            resampler = room.passthrough_resamplers.get(key)
            if resampler is None:
                resampler = StatefulResampler(
                    self.settings.input_sample_rate,
                    self.settings.output_sample_rate,
                )
                room.passthrough_resamplers[key] = resampler
            pcm_24k = resampler.process(pcm_16k)
            self._ensure_outbound_buffer(room, target_peer_id).push(pcm_24k)
            return

        now = self._clock()
        if (now - room.last_idle_check_ts) >= self.idle_check_interval_seconds:
            room.last_idle_check_ts = now
            await self.close_idle_sessions(room_id)

        rms = int16_pcm_rms(pcm_16k)
        is_speech = rms >= self.speech_rms_threshold
        streak = (room.speech_streak.get(sender_peer_id, 0) + 1) if is_speech else 0
        room.speech_streak[sender_peer_id] = streak
        speech_debounced = streak >= self.speech_onset_frames

        key = (sender_peer_id, target_peer_id)
        target_cfg = room.peers[target_peer_id]

        if self.settings.duplex_mode == "half_duplex":
            if room.active_speaker_id is not None and room.active_speaker_id != sender_peer_id:
                if now >= room.active_speaker_until:
                    room.active_speaker_id = None
                    room.active_speaker_until = 0.0
                else:
                    return

            if room.active_speaker_id is None:
                if not speech_debounced:
                    return
                for other_key in [k for k in list(room.sessions.keys()) if k != key]:
                    old = room.sessions.pop(other_key, None)
                    if old is not None:
                        await old.close()
                room.active_speaker_id = sender_peer_id
                room.active_speaker_until = now + self.speaker_hold_seconds
            elif is_speech:
                room.active_speaker_until = now + self.speaker_hold_seconds

            if target_cfg.ducking_enabled and target_cfg.ducking_gain > 0.0:
                self._push_duck_audio(room, target_peer_id, pcm_16k, is_speech=is_speech)
            await self._send_or_recover(room, sender_peer_id, target_peer_id, pcm_16k, is_speech=is_speech)
            return

        # full_duplex: allow parallel A->B and B->A sessions.
        if target_cfg.ducking_enabled and target_cfg.ducking_gain > 0.0:
            self._push_duck_audio(room, target_peer_id, pcm_16k, is_speech=is_speech)
        session = room.sessions.get(key)
        if (session is None or not session.is_running) and not speech_debounced:
            return
        await self._send_or_recover(room, sender_peer_id, target_peer_id, pcm_16k, is_speech=is_speech)

    def pop_outbound_frame(self, room_id: str, target_peer_id: str) -> tuple[bytes, bool]:
        """Pop one 20ms 24kHz mono int16 frame for `target_peer_id`, with gated ducking."""
        frame_bytes = (
            int(round(self.settings.output_sample_rate * self.settings.frame_ms / 1000.0)) * 2
        )
        room = self._rooms.get(room_id)
        if room is None:
            return b"\x00" * frame_bytes, False

        buf = room.outbound_buffers.get(target_peer_id)
        if buf is None:
            return b"\x00" * frame_bytes, False

        frame, is_underrun = buf.pop_frame()

        target_cfg = room.peers.get(target_peer_id)
        if target_cfg is not None and target_cfg.ducking_enabled and target_cfg.ducking_gain > 0.0:
            raw_16k = self._pop_duck_frame(room, target_peer_id)
            if raw_16k:
                resampler = room.duck_resamplers.get(target_peer_id)
                if resampler is None:
                    resampler = StatefulResampler(
                        self.settings.input_sample_rate,
                        self.settings.output_sample_rate,
                    )
                    room.duck_resamplers[target_peer_id] = resampler
                frame = mix_ducked_pcm(
                    frame,
                    raw_16k,
                    duck_gain=target_cfg.ducking_gain,
                    translated_rate=self.settings.output_sample_rate,
                    raw_rate=self.settings.input_sample_rate,
                    resampler=resampler,
                )

        if is_underrun:
            self.telemetry.record_underrun(
                1,
                room_id=room_id,
                target_peer_id=target_peer_id,
            )

        count = room.pop_counters.get(target_peer_id, 0) + 1
        room.pop_counters[target_peer_id] = count
        if count % 100 == 0:
            self.telemetry.record_queue_depth(
                buf.buffered_ms,
                room_id=room_id,
                target_peer_id=target_peer_id,
            )
        return frame, is_underrun

    async def close_room(self, room_id: str) -> None:
        room = self._rooms.pop(room_id, None)
        if room is None:
            return
        room.generation += 1
        await self._cancel_and_await_tasks(room.prewarm_tasks)
        await self._cancel_and_await_tasks(room.swap_tasks)
        await self._cancel_and_await_tasks(room.caption_tasks)
        await self._close_all_room_sessions(room)
        room.pending_peers.clear()
        room.peers.clear()
        room.outbound_buffers.clear()
        room.duck_buffers.clear()
        room.duck_carry.clear()
        room.duck_resamplers.clear()
        room.preroll_buffers.clear()
        room.passthrough_resamplers.clear()
        room.speech_streak.clear()
        room.last_errors.clear()
        room.reconnect_after.clear()
        room.last_error_key_ts.clear()

    async def close_all(self) -> None:
        for room_id in list(self._rooms.keys()):
            await self.close_room(room_id)
