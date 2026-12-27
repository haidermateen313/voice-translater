"""Unit tests for backend.room_manager."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import numpy as np
import pytest

from backend.config import Settings
from backend.profile_store import ProfileStore
from backend.room_manager import PeerConfig, RoomManager
from backend.telemetry import TelemetryStore
from backend.translator_session import TranslationOutput


def _speech_pcm_16k(amp: int = 5000, samples: int = 320) -> bytes:
    return np.full(samples, amp, dtype=np.int16).tobytes()


class RecordingDriver:
    """Mock driver recording lifecycle events and optionally failing connect."""

    def __init__(self, fail_connect_exc: Exception | None = None, echo_audio: bool = False):
        self.fail_connect_exc = fail_connect_exc
        self.echo_audio = echo_audio
        self.connected = False
        self.closed = False
        self.sent_count = 0
        self.target_lang: str | None = None
        self.system_instruction: str | None = None
        self._q: asyncio.Queue[TranslationOutput | None] = asyncio.Queue()

    async def connect(self, *, model: str, config: object) -> None:
        if self.fail_connect_exc is not None:
            raise self.fail_connect_exc
        self.connected = True
        self.closed = False
        tc = getattr(config, "translation_config", None)
        self.target_lang = getattr(tc, "target_language_code", None)
        self.system_instruction = getattr(config, "system_instruction", None)

    async def send_audio(self, pcm_16k: bytes) -> None:
        self.sent_count += 1
        if self.echo_audio:
            await self._q.put(TranslationOutput(audio_24k=b"\x01\x00" * 960))

    async def receive(self) -> AsyncIterator[TranslationOutput]:
        while not self.closed:
            item = await self._q.get()
            if item is None:
                break
            yield item

    async def close(self) -> None:
        self.closed = True
        self.connected = False
        await self._q.put(None)


def _make_manager(
    tmp_path: Path,
    *,
    duplex_mode: str = "half_duplex",
    swap_mode: str = "hard_swap",
    idle_close_seconds: float = 90.0,
    driver_factory=None,
    clock=None,
):
    settings = Settings(
        duplex_mode=duplex_mode,
        swap_mode=swap_mode,
        idle_close_seconds=idle_close_seconds,
        prewarm_sessions=False,
        profiles_dir=str(tmp_path / "profiles"),
        logs_dir=str(tmp_path / "logs"),
        prebuffer_ms=0,
    )
    store = ProfileStore(tmp_path / "profiles")
    telemetry = TelemetryStore(tmp_path / "logs")
    kwargs = {"driver_factory": driver_factory, "speech_onset_frames": 1}
    if clock is not None:
        kwargs["clock"] = clock
    return RoomManager(settings, store, telemetry, **kwargs)


@pytest.mark.asyncio
async def test_concrete_same_language_passthrough_never_auto(tmp_path: Path):
    created: list[RecordingDriver] = []
    mgr = _make_manager(tmp_path, driver_factory=lambda: created.append(RecordingDriver()) or created[-1])

    mgr.register_peer("r1", PeerConfig(peer_id="a", hear_language="en"))
    mgr.register_peer("r1", PeerConfig(peer_id="b", hear_language="en"))
    assert mgr.is_concrete_same_language("r1") is True

    await mgr.ingest_peer_audio("r1", "a", _speech_pcm_16k())
    assert len(created) == 0  # Bypassed Gemini completely
    frame_b, underrun_b = mgr.pop_outbound_frame("r1", "b")
    assert underrun_b is False
    assert len(frame_b) == 960
    # Never routed back to sender (cleanly empty buffer emits silence with is_underrun=False)
    frame_a, underrun_a = mgr.pop_outbound_frame("r1", "a")
    assert frame_a == b"\x00" * 960
    assert underrun_a is False

    # Two 'auto' peers must NOT trigger passthrough!
    mgr.register_peer("r2", PeerConfig(peer_id="a", hear_language="auto"))
    mgr.register_peer("r2", PeerConfig(peer_id="b", hear_language="auto"))
    assert mgr.is_concrete_same_language("r2") is False
    await mgr.close_all()


@pytest.mark.asyncio
async def test_half_duplex_keeps_only_one_session_open(tmp_path: Path):
    now = [10.0]
    created: list[RecordingDriver] = []

    def factory():
        d = RecordingDriver()
        created.append(d)
        return d

    mgr = _make_manager(tmp_path, duplex_mode="half_duplex", swap_mode="hard_swap", driver_factory=factory, clock=lambda: now[0])
    mgr.register_peer("r1", PeerConfig(peer_id="a", hear_language="ur"))
    mgr.register_peer("r1", PeerConfig(peer_id="b", hear_language="en"))

    # A speaks -> opens A->B session targeting 'en'
    await mgr.ingest_peer_audio("r1", "a", _speech_pcm_16k())
    assert len(created) == 1
    assert created[0].target_lang == "en"
    assert created[0].closed is False

    # B tries to interrupt immediately (inside 1.2s hold window) -> blocked
    now[0] = 10.5
    await mgr.ingest_peer_audio("r1", "b", _speech_pcm_16k())
    assert len(created) == 1

    # After hold window expires, B takes the floor -> A->B closed before B->A opens
    now[0] = 12.0
    await mgr.ingest_peer_audio("r1", "b", _speech_pcm_16k())
    assert len(created) == 2
    assert created[0].closed is True
    assert created[1].target_lang == "ur"
    assert created[1].closed is False
    await mgr.close_all()


@pytest.mark.asyncio
async def test_blue_green_swap_and_429_fallback_to_hard_swap(tmp_path: Path):
    calls = {"n": 0}
    created: list[RecordingDriver] = []

    def factory_ok():
        d = RecordingDriver()
        created.append(d)
        return d

    mgr = _make_manager(tmp_path, duplex_mode="full_duplex", swap_mode="blue_green", driver_factory=factory_ok)
    mgr.register_peer("r1", PeerConfig(peer_id="a", hear_language="ur"))
    mgr.register_peer("r1", PeerConfig(peer_id="b", hear_language="en"))
    await mgr.ingest_peer_audio("r1", "a", _speech_pcm_16k())
    assert len(created) == 1

    # Updating b's hear_language swaps A->B cleanly via blue_green
    await mgr.update_peer_config("r1", "b", {"hear_language": "ja"})
    assert len(created) == 2
    assert created[0].closed is True
    assert created[1].target_lang == "ja"
    assert mgr.get_room_state("r1")["last_swap_mode"] == "blue_green"
    await mgr.close_all()

    # Now simulate 429 on blue_green warm standby -> fallback closes old then opens new (hard_swap)
    def factory_429_on_second():
        calls["n"] += 1
        if calls["n"] == 2:
            return RecordingDriver(fail_connect_exc=RuntimeError("429 RESOURCE_EXHAUSTED"))
        return RecordingDriver()

    mgr2 = _make_manager(tmp_path, duplex_mode="full_duplex", swap_mode="blue_green", driver_factory=factory_429_on_second)
    mgr2.register_peer("r2", PeerConfig(peer_id="a", hear_language="ur"))
    mgr2.register_peer("r2", PeerConfig(peer_id="b", hear_language="en"))
    await mgr2.ingest_peer_audio("r2", "a", _speech_pcm_16k())
    await mgr2.update_peer_config("r2", "b", {"hear_language": "zh"})
    assert mgr2.get_room_state("r2")["last_swap_mode"] == "hard_swap"
    assert mgr2.get_room_state("r2")["status_alert"]["code"] == "rate_limit_429"
    await mgr2.close_all()


@pytest.mark.asyncio
async def test_idle_session_auto_close_and_unregister_cleanup(tmp_path: Path):
    now = [0.0]
    created: list[RecordingDriver] = []

    def factory():
        d = RecordingDriver()
        created.append(d)
        return d

    mgr = _make_manager(tmp_path, idle_close_seconds=90.0, driver_factory=factory, clock=lambda: now[0])
    mgr.register_peer("r1", PeerConfig(peer_id="a", hear_language="ur"))
    mgr.register_peer("r1", PeerConfig(peer_id="b", hear_language="en"))
    await mgr.ingest_peer_audio("r1", "a", _speech_pcm_16k())
    assert len(created) == 1
    assert created[0].closed is False

    # Advance past idle_close_seconds -> proactively closes before Gemini 120s WS 1008
    now[0] = 95.0
    closed_count = await mgr.close_idle_sessions("r1")
    assert closed_count == 1
    assert created[0].closed is True

    # Next speech lazily reopens session
    await mgr.ingest_peer_audio("r1", "a", _speech_pcm_16k())
    assert len(created) == 2
    assert created[1].closed is False

    # Unregistering a peer closes active session cleanly
    await mgr.unregister_peer("r1", "a")
    assert created[1].closed is True
    await mgr.close_all()


@pytest.mark.asyncio
async def test_ducking_byte_fifo_handles_10ms_chunks_and_caps_drift(tmp_path: Path):
    mgr = _make_manager(tmp_path, driver_factory=lambda: RecordingDriver())
    mgr.register_peer("r1", PeerConfig(peer_id="a", hear_language="ur"))
    mgr.register_peer(
        "r1",
        PeerConfig(peer_id="b", hear_language="en", ducking_enabled=True, ducking_gain=0.12),
    )

    # Feed two 10ms chunks (160 samples = 320 bytes each @ 16kHz) -> exactly 20ms total (640 bytes).
    chunk_10ms = np.full(160, 10000, dtype=np.int16).tobytes()
    await mgr.ingest_peer_audio("r1", "a", chunk_10ms)
    await mgr.ingest_peer_audio("r1", "a", chunk_10ms)

    # Replace outbound translated buffer with silence via clear + push 20ms zeros to isolate duck mix.
    room = mgr.get_or_create_room("r1")
    room.outbound_buffers["b"].clear()
    room.outbound_buffers["b"].push(b"\x00\x00" * 480)

    frame, underrun = mgr.pop_outbound_frame("r1", "b")
    assert underrun is False
    samples = np.frombuffer(frame, dtype=np.int16)
    assert samples.shape[0] == 480
    # Entire 20ms frame carries gated audio across both 10ms halves (smooth fade-in/out edges).
    assert int(samples[0]) == 0
    assert np.allclose(samples[100:200], 1200, atol=2)
    assert np.allclose(samples[280:380], 1200, atol=2)
    assert int(samples[-1]) == 0

    # Overfill with 100 x 10ms chunks (1000ms) -> FIFO must stay capped at <= 400ms (20 * 640 bytes).
    for _ in range(100):
        await mgr.ingest_peer_audio("r1", "a", chunk_10ms)
    assert len(room.duck_buffers["b"]) <= 20 * 640
    await mgr.close_all()


@pytest.mark.asyncio
async def test_full_duplex_prewarms_both_sessions_on_second_peer_join(tmp_path: Path):
    created: list[RecordingDriver] = []

    def factory():
        d = RecordingDriver()
        created.append(d)
        return d

    settings = Settings(
        duplex_mode="full_duplex",
        swap_mode="hard_swap",
        prewarm_sessions=True,
        prebuffer_ms=20,
        max_buffer_ms=500,
        profiles_dir=str(tmp_path / "profiles"),
        logs_dir=str(tmp_path / "logs"),
    )
    store = ProfileStore(tmp_path / "profiles")
    telemetry = TelemetryStore(tmp_path / "logs")
    mgr = RoomManager(settings, store, telemetry, driver_factory=factory)

    mgr.register_peer("pw", PeerConfig(peer_id="a", hear_language="ur"))
    await asyncio.sleep(0.02)
    assert len(created) == 0  # Only 1 peer so far

    mgr.register_peer("pw", PeerConfig(peer_id="b", hear_language="en"))
    await asyncio.sleep(0.03)
    assert len(created) == 2
    assert {d.target_lang for d in created} == {"en", "ur"}
    assert all(not d.closed for d in created)
    await mgr.close_all()


@pytest.mark.asyncio
async def test_ghost_pending_peer_never_hijacks_routing(tmp_path: Path):
    now = [10.0]
    created: list[RecordingDriver] = []

    def factory():
        d = RecordingDriver()
        created.append(d)
        return d

    settings = Settings(
        duplex_mode="full_duplex",
        swap_mode="hard_swap",
        prewarm_sessions=True,
        prebuffer_ms=20,
        max_buffer_ms=500,
        profiles_dir=str(tmp_path / "profiles"),
        logs_dir=str(tmp_path / "logs"),
    )
    store = ProfileStore(tmp_path / "profiles")
    telemetry = TelemetryStore(tmp_path / "logs")
    mgr = RoomManager(
        settings,
        store,
        telemetry,
        driver_factory=factory,
        pending_peer_ttl_seconds=120.0,
        clock=lambda: now[0],
    )

    # Ghost peer requests /api/token but NEVER joins LiveKit.
    mgr.stage_peer("room-g", PeerConfig(peer_id="host-8073", hear_language="en"))
    assert mgr.get_room_state("room-g")["peers"] == {}
    assert mgr.get_room_state("room-g")["pending_peer_ids"] == ["host-8073"]

    # Updating pending peer config works before join.
    await mgr.update_peer_config("room-g", "host-8073", {"hear_language": "ja"})

    # Two real peers request tokens and actually connect to LiveKit.
    mgr.stage_peer("room-g", PeerConfig(peer_id="host-A", hear_language="ur"))
    mgr.stage_peer("room-g", PeerConfig(peer_id="host-B", hear_language="en"))
    mgr.mark_peer_connected("room-g", "host-A", "Alice")
    mgr.mark_peer_connected("room-g", "host-B", "Bob")
    await asyncio.sleep(0.03)

    state = mgr.get_room_state("room-g")
    assert set(state["peers"].keys()) == {"host-A", "host-B"}
    assert state["pending_peer_ids"] == ["host-8073"]

    # Routing MUST target only connected peers (host-A <-> host-B), never ghost host-8073!
    sessions_pairs = {
        (s["sender_peer_id"], s["target_peer_id"]) for s in state["active_sessions"]
    }
    assert sessions_pairs == {("host-A", "host-B"), ("host-B", "host-A")}
    assert all("host-8073" not in pair for pair in sessions_pairs)

    await mgr.ingest_peer_audio("room-g", "host-A", _speech_pcm_16k())
    await mgr.ingest_peer_audio("room-g", "host-B", _speech_pcm_16k())
    pairs_after = {
        (s["sender_peer_id"], s["target_peer_id"])
        for s in mgr.get_room_state("room-g")["active_sessions"]
    }
    assert pairs_after == {("host-A", "host-B"), ("host-B", "host-A")}

    # close_room clears active sessions, active peers, AND pending ghosts.
    await mgr.close_room("room-g")
    cleared_state = mgr.get_room_state("room-g")
    assert cleared_state["peers"] == {}
    assert cleared_state["pending_peer_ids"] == []
    assert cleared_state["active_sessions"] == []
    assert all(d.closed for d in created)

    # Also verify TTL expiry cleans unjoined staged peers.
    mgr.stage_peer("room-ttl", PeerConfig(peer_id="ghost-ttl", hear_language="en"))
    now[0] = 140.0
    assert mgr.get_room_state("room-ttl")["pending_peer_ids"] == []
    await mgr.close_all()


class _FakeStatusTransport:
    def __init__(self) -> None:
        self.statuses: list[dict] = []

    async def send_translated_audio(self, target_peer_id: str, pcm_24k: bytes) -> None:
        pass

    async def send_caption(self, payload: dict) -> None:
        pass

    async def send_control_state(self, state: dict) -> None:
        pass

    async def send_status(self, payload: dict) -> None:
        self.statuses.append(payload)

    async def set_ducking(self, target_peer_id: str, enabled: bool, gain: float) -> None:
        pass


@pytest.mark.asyncio
async def test_429_alert_cooldown_and_1011_auto_recovery(tmp_path: Path):
    now = [100.0]
    attempts = {"n": 0}
    transport = _FakeStatusTransport()

    class FlakySendDriver(RecordingDriver):
        def __init__(self, fail_send_exc: Exception | None = None, fail_connect_exc: Exception | None = None):
            super().__init__(fail_connect_exc=fail_connect_exc)
            self.fail_send_exc = fail_send_exc

        async def send_audio(self, pcm_16k: bytes) -> None:
            if self.fail_send_exc is not None:
                raise self.fail_send_exc
            await super().send_audio(pcm_16k)

    def factory_429():
        attempts["n"] += 1
        return FlakySendDriver(fail_connect_exc=RuntimeError("429 RESOURCE_EXHAUSTED"))

    mgr = _make_manager(tmp_path, duplex_mode="full_duplex", driver_factory=factory_429, clock=lambda: now[0])
    mgr.attach_transport("r-429", transport)
    mgr.register_peer("r-429", PeerConfig(peer_id="a", hear_language="ur"))
    mgr.register_peer("r-429", PeerConfig(peer_id="b", hear_language="en"))

    # First speech hits 429 -> emits rate_limit_429 status alert and does NOT raise.
    await mgr.ingest_peer_audio("r-429", "a", _speech_pcm_16k())
    assert attempts["n"] == 1
    assert mgr.get_room_state("r-429")["status_alert"]["code"] == "rate_limit_429"
    assert transport.statuses[-1]["rate_limited"] is True
    assert transport.statuses[-1]["action"] == "check_quota"

    # Immediate retries inside 15s cooldown MUST be suppressed (no tight-loop spam!).
    now[0] = 105.0
    await mgr.ingest_peer_audio("r-429", "a", _speech_pcm_16k())
    assert attempts["n"] == 1
    await mgr.close_all()

    # Now test transient 1011 send error -> auto-recover after 2s cooldown -> gemini_recovered.
    now[0] = 200.0
    recovery_transport = _FakeStatusTransport()
    calls = {"n": 0}

    def factory_1011_then_ok():
        calls["n"] += 1
        if calls["n"] == 1:
            return FlakySendDriver(fail_send_exc=RuntimeError("sent 1011 keepalive ping timeout"))
        return FlakySendDriver()

    mgr2 = _make_manager(tmp_path, duplex_mode="full_duplex", driver_factory=factory_1011_then_ok, clock=lambda: now[0])
    mgr2.attach_transport("r-1011", recovery_transport)
    mgr2.register_peer("r-1011", PeerConfig(peer_id="a", hear_language="ur"))
    mgr2.register_peer("r-1011", PeerConfig(peer_id="b", hear_language="en"))

    await mgr2.ingest_peer_audio("r-1011", "a", _speech_pcm_16k())
    assert calls["n"] == 1
    assert recovery_transport.statuses[-1]["code"] == "ws_timeout_1011"
    assert recovery_transport.statuses[-1]["type"] == "gemini_error"

    # Inside 2s cooldown -> skipped cleanly.
    now[0] = 200.5
    await mgr2.ingest_peer_audio("r-1011", "a", _speech_pcm_16k())
    assert calls["n"] == 1

    # After 2s cooldown -> reconnects cleanly and broadcasts gemini_recovered!
    now[0] = 203.0
    await mgr2.ingest_peer_audio("r-1011", "a", _speech_pcm_16k())
    assert calls["n"] == 2
    assert recovery_transport.statuses[-1]["type"] == "gemini_recovered"
    assert mgr2.get_room_state("r-1011")["status_alert"] is None
    await mgr2.close_all()


def test_telemetry_throttles_high_frequency_disk_writes(tmp_path: Path):
    store = TelemetryStore(
        logs_dir=tmp_path / "logs",
        disk_throttle_seconds=2.0,
        flush_batch_size=20,
        flush_interval_seconds=1.0,
    )
    for _ in range(100):
        store.record_underrun(1, room_id="r1", target_peer_id="p1")
        store.record_queue_depth(40.0, room_id="r1", target_peer_id="p1")
    store.flush()
    store.close()

    # In-memory counter is exact (100 underruns), while JSONL disk writes were throttled to 1 each.
    assert store.summary()["underruns"] == 100
    assert "log_path" not in store.summary()
    lines = (tmp_path / "logs" / "telemetry.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2


@pytest.mark.asyncio
async def test_ducking_byte_fifo_skips_passthrough_and_clears_on_disable(tmp_path: Path):
    mgr = _make_manager(tmp_path, driver_factory=lambda: RecordingDriver())
    mgr.register_peer("rp", PeerConfig(peer_id="a", hear_language="en"))
    mgr.register_peer("rp", PeerConfig(peer_id="b", hear_language="en", ducking_enabled=True, ducking_gain=0.12))
    await mgr.ingest_peer_audio("rp", "a", _speech_pcm_16k())
    # In passthrough mode duck buffer MUST stay empty (no 1.12x double-mix clipping).
    assert len(mgr._rooms["rp"].duck_buffers["b"]) == 0
    await mgr.update_peer_config("rp", "b", {"ducking_enabled": False})
    assert len(mgr._rooms["rp"].duck_buffers["b"]) == 0
    await mgr.close_all()


@pytest.mark.asyncio
async def test_host_master_controls_and_two_frame_onset_debounce(tmp_path: Path):
    created: list[RecordingDriver] = []

    def factory():
        d = RecordingDriver()
        created.append(d)
        return d

    settings = Settings(
        duplex_mode="half_duplex",
        swap_mode="hard_swap",
        prebuffer_ms=20,
        max_buffer_ms=1200,
        default_ducking_level=0.0,
        profiles_dir=str(tmp_path / "profiles"),
        logs_dir=str(tmp_path / "logs"),
    )
    store = ProfileStore(tmp_path / "profiles")
    telemetry = TelemetryStore(tmp_path / "logs")
    mgr = RoomManager(settings, store, telemetry, driver_factory=factory, speech_onset_frames=2)

    mgr.stage_peer("studio-1", PeerConfig(peer_id="host-1", role="host", hear_language="ur"))
    host_token = mgr.get_host_token("studio-1")
    assert host_token is not None

    # Host configures room BEFORE guest joins.
    state = await mgr.update_room_controls(
        "studio-1",
        {
            "host_hear_language": "ur",
            "guest_hear_language": "ja",
            "profile_id": "client_hunting_energetic",
            "vad_silence_duration_ms": 150,
            "ducking_gain": 0.05,
        },
    )
    assert "host_token" not in state
    assert state["default_guest_hear_language"] == "ja"
    assert state["profile_id"] == "client_hunting_energetic"
    assert state["vad_silence_duration_ms"] == 150
    assert state["ducking_enabled"] is True
    assert state["ducking_gain"] == pytest.approx(0.05)

    # Guest connects and inherits Host's configured language, profile, and mix %!
    mgr.mark_peer_connected("studio-1", "host-1", "Host")
    mgr.stage_peer("studio-1", PeerConfig(peer_id="guest-1", role="guest", hear_language="en"))
    guest_cfg = mgr.mark_peer_connected("studio-1", "guest-1", "Client")
    assert guest_cfg.hear_language == "ja"
    assert guest_cfg.profile_id == "client_hunting_energetic"
    assert guest_cfg.ducking_gain == pytest.approx(0.05)

    # 2-frame debounce: single click does NOT open Gemini; 2nd consecutive speech frame DOES!
    await mgr.ingest_peer_audio("studio-1", "host-1", _speech_pcm_16k())
    assert len(created) == 0
    await mgr.ingest_peer_audio("studio-1", "host-1", _speech_pcm_16k())
    assert len(created) == 1
    assert created[0].target_lang == "ja"

    # Setting ducking_gain=0.0 disables ducking & clears buffers cleanly.
    st2 = await mgr.update_room_controls("studio-1", {"ducking_gain": 0.0, "guest_hear_language": "en"})
    assert st2["ducking_enabled"] is False
    assert len(mgr._rooms["studio-1"].duck_buffers["guest-1"]) == 0
    assert len(created) == 2
    assert created[1].target_lang == "en"
    assert "host_token" not in st2
    await mgr.close_all()
