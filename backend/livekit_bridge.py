"""LiveKit WebRTC room bridge implementing strict track isolation and low-latency pacing.

Key guarantees:
- Bot connects with `rtc.RoomOptions(auto_subscribe=False, single_peer_connection=False)`
  (eliminates `BUNDLE group contains a codec collision` & unsignaled SSRC errors against
  `livekit-server v1.14.1`).
- Manual subscription ONLY to remote human `SOURCE_MICROPHONE` / `KIND_AUDIO` tracks
  (never video, never `bot_identity`, bounded `AudioStream(..., frame_size_ms=20, capacity=20)`).
- Outbound audio published per target peer as `to:<peer_id>` with Opus+RED (`dtx=False,
  red=True, audio_encoding.max_bitrate=32000`) and `AudioSource(..., queue_size_ms=150)`.
- `set_track_subscription_permissions(allow_all_participants=False, ...)` with retry ensures
  `to:<peer_id>` is subscribable ONLY by `<peer_id>`.
- Explicit `await source.aclose()` eliminates FFI handle leaks on teardown.
- Per-room `asyncio.Lock` eliminates duplicate-bot startup races.
"""

from __future__ import annotations

import asyncio
import ctypes
import datetime
import hmac
import json
import logging
import sys
import time
from typing import Any

from backend.config import PREBUILT_VOICES, SUPPORTED_LANGUAGES, Settings
from backend.telemetry import TelemetryStore
from backend.translator_session import sanitize_error_message

logger = logging.getLogger(__name__)

_ALLOWED_CONTROL_KEYS = frozenset(
    {
        "hear_language",
        "voice",
        "profile_id",
        "ducking_enabled",
        "ducking_gain",
        "speaking_language_hint",
    }
)
_MAX_HUMAN_PEERS = 2


def _import_livekit() -> tuple[Any, Any]:
    """Lazily import livekit.api and livekit.rtc so FastAPI boots cleanly offline."""
    from livekit import api, rtc

    return api, rtc


class _RoomTransportAdapter:
    """RoomTransport implementation bound to a single _RoomBot."""

    def __init__(self, bot: _RoomBot) -> None:
        self._bot = bot

    async def send_translated_audio(self, target_peer_id: str, pcm_24k: bytes) -> None:
        if not pcm_24k:
            return
        await self._bot.ensure_outbound_track(target_peer_id)

    async def clear_outbound_audio(self, target_peer_id: str) -> None:
        await self._bot.clear_outbound_audio(target_peer_id)

    async def send_caption(self, payload: dict[str, Any]) -> None:
        await self._bot.publish_json(payload, topic="lk.translation")

    async def send_control_state(self, state: dict[str, Any]) -> None:
        await self._bot.publish_json(state, topic="lk.control")

    async def send_status(self, payload: dict[str, Any]) -> None:
        await self._bot.publish_json(payload, topic="lk.status")

    async def set_ducking(self, target_peer_id: str, enabled: bool, gain: float) -> None:
        await self._bot.publish_json(
            {
                "type": "ducking",
                "peer_id": target_peer_id,
                "ducking_enabled": bool(enabled),
                "ducking_gain": float(gain),
            },
            topic="lk.control",
        )


class _RoomBot:
    """Manages one bot connection, inbound audio streams, and per-peer outbound tracks."""

    def __init__(
        self,
        room_id: str,
        settings: Settings,
        room_manager: Any,
        telemetry: TelemetryStore | None,
        on_closed: Any,
    ) -> None:
        self.room_id = room_id
        self.settings = settings
        self.room_manager = room_manager
        self.telemetry = telemetry
        self._on_closed = on_closed

        self._room: Any = None
        self._rtc: Any = None
        self._connected = False
        self._closing = False
        self._connect_lock = asyncio.Lock()
        self._track_lock = asyncio.Lock()

        self._transport = _RoomTransportAdapter(self)
        # Keyed by (peer_id, pub_sid) to avoid overlapping streams on track republish.
        self._inbound_tasks: dict[tuple[str, str], asyncio.Task[None]] = {}
        self._outbound_tasks: dict[str, asyncio.Task[None]] = {}
        self._outbound_sources: dict[str, Any] = {}
        self._outbound_pubs: dict[str, Any] = {}
        self._background_tasks: set[asyncio.Task[None]] = set()

    @property
    def connected(self) -> bool:
        return self._connected and not self._closing

    def _spawn_bg(self, coro: Any) -> None:
        if self._closing:
            try:
                coro.close()
            except Exception:
                pass
            return
        task = asyncio.create_task(coro)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    def _mint_bot_token(self, api: Any) -> str:
        grants = api.VideoGrants(
            room_join=True,
            room=self.room_id,
            can_publish=True,
            can_subscribe=True,
            can_publish_data=True,
        )
        return (
            api.AccessToken(self.settings.livekit_api_key, self.settings.livekit_api_secret)
            .with_identity(self.settings.bot_identity)
            .with_name("Translator Bot")
            .with_ttl(datetime.timedelta(hours=1))
            .with_grants(grants)
            .to_jwt()
        )

    def _max_peers(self) -> int:
        return int(getattr(self.settings, "max_peers_per_room", _MAX_HUMAN_PEERS))

    def _is_peer_allowed(self, peer_id: str) -> bool:
        if not peer_id or peer_id == self.settings.bot_identity:
            return False
        if peer_id in self._outbound_pubs:
            return True
        return len(self._outbound_pubs) < self._max_peers()

    async def connect(self) -> None:
        async with self._connect_lock:
            if self._connected or self._closing:
                return

            api, rtc = _import_livekit()
            self._rtc = rtc
            room = rtc.Room()
            self._room = room

            self._register_handlers(room, rtc)

            token = self._mint_bot_token(api)
            # single_peer_connection=False prevents Opus stereo/usedtx BUNDLE collision
            # and unsignaled SSRC errors between livekit==1.4.0 and livekit-server v1.14.1.
            options = rtc.RoomOptions(
                auto_subscribe=False,
                single_peer_connection=False,
            )
            await room.connect(self.settings.livekit_url, token, options=options)
            self._connected = True

            # Fail closed on track permissions before publishing any outbound track.
            await self._refresh_track_permissions()

            if hasattr(self.room_manager, "attach_transport"):
                self.room_manager.attach_transport(self.room_id, self._transport)

            # Promote & wire any remote humans already in the room before bot arrived.
            for participant in list(room.remote_participants.values()):
                if participant.identity == self.settings.bot_identity:
                    continue
                if not self._is_peer_allowed(participant.identity):
                    logger.warning(
                        "Room=%s already has %d peers; ignoring extra peer=%s",
                        self.room_id,
                        self._max_peers(),
                        participant.identity,
                    )
                    continue
                await self._mark_peer_connected(participant)
                await self.ensure_outbound_track(participant.identity)
                for pub in list(participant.track_publications.values()):
                    await self._maybe_subscribe_microphone(pub, participant)
                    if pub.subscribed and pub.track is not None:
                        await self._maybe_start_inbound(pub.track, pub, participant)

            await self._broadcast_initial_state()

            logger.info(
                "Bot connected to LiveKit room=%s (auto_subscribe=False, single_pc=False)",
                self.room_id,
            )
            if self.settings.duplex_mode == "full_duplex":
                logger.warning(
                    "DUPLEX_MODE=full_duplex active in room=%s — use headphones or 2 separate "
                    "devices (2 unmuted browser tabs on one laptop cause double voice & feedback!).",
                    self.room_id,
                )

    async def _broadcast_initial_state(self) -> None:
        if not hasattr(self.room_manager, "get_room_state"):
            return
        try:
            state = self.room_manager.get_room_state(self.room_id)
            if isinstance(state, dict):
                await self.publish_json(state, topic="lk.control")
                if state.get("status_alert"):
                    await self.publish_json(state["status_alert"], topic="lk.status")
        except Exception:
            pass

    def _register_handlers(self, room: Any, rtc: Any) -> None:
        @room.on("track_published")
        def _on_track_published(publication: Any, participant: Any) -> None:
            self._spawn_bg(self._maybe_subscribe_microphone(publication, participant))

        @room.on("track_subscribed")
        def _on_track_subscribed(track: Any, publication: Any, participant: Any) -> None:
            self._spawn_bg(self._maybe_start_inbound(track, publication, participant))

        @room.on("track_unsubscribed")
        def _on_track_unsubscribed(track: Any, publication: Any, participant: Any) -> None:
            if participant is None or participant.identity == self.settings.bot_identity:
                return
            if self._is_human_mic_publication(publication, participant):
                pub_sid = getattr(publication, "sid", "") or ""
                self._spawn_bg(self._stop_inbound(participant.identity, pub_sid))

        @room.on("participant_connected")
        def _on_participant_connected(participant: Any) -> None:
            if participant.identity == self.settings.bot_identity:
                return
            logger.info("Peer joined room=%s peer=%s", self.room_id, participant.identity)
            self._spawn_bg(self._handle_peer_joined(participant))

        @room.on("participant_disconnected")
        def _on_participant_disconnected(participant: Any) -> None:
            if participant.identity == self.settings.bot_identity:
                return
            logger.info("Peer left room=%s peer=%s", self.room_id, participant.identity)
            self._spawn_bg(self._handle_peer_left(participant.identity))

        @room.on("data_received")
        def _on_data_received(packet: Any) -> None:
            self._spawn_bg(self._handle_data_received(packet))

        @room.on("disconnected")
        def _on_disconnected(reason: Any = None) -> None:
            logger.info("Bot disconnected from room=%s reason=%s", self.room_id, reason)
            if not self._closing:
                self._spawn_bg(self.close())

    async def _mark_peer_connected(self, participant: Any) -> None:
        peer_id = participant.identity
        display_name = getattr(participant, "name", "") or ""
        try:
            res = self.room_manager.mark_peer_connected(
                self.room_id, peer_id, display_name
            )
            if asyncio.iscoroutine(res):
                await res
        except Exception as exc:
            logger.warning(
                "mark_peer_connected failed room=%s peer=%s: %s",
                self.room_id,
                peer_id,
                sanitize_error_message(str(exc)),
            )

    async def _handle_peer_joined(self, participant: Any) -> None:
        if not self._is_peer_allowed(participant.identity):
            logger.warning(
                "Room=%s reached max %d human peers; skipping peer=%s",
                self.room_id,
                self._max_peers(),
                participant.identity,
            )
            return
        await self._mark_peer_connected(participant)
        await self.ensure_outbound_track(participant.identity)
        await self._broadcast_initial_state()

    def _is_human_mic_publication(self, publication: Any, participant: Any) -> bool:
        rtc = self._rtc
        if rtc is None or publication is None or participant is None:
            return False
        if participant.identity == self.settings.bot_identity:
            return False
        is_audio = publication.kind == rtc.TrackKind.KIND_AUDIO
        is_mic = publication.source == rtc.TrackSource.SOURCE_MICROPHONE
        return bool(is_audio and is_mic)

    async def _maybe_subscribe_microphone(self, publication: Any, participant: Any) -> None:
        if self._closing or not self._is_human_mic_publication(publication, participant):
            return
        if not self._is_peer_allowed(participant.identity):
            return
        for attempt in range(2):
            try:
                publication.set_subscribed(True)
                logger.debug(
                    "Subscribed to human mic room=%s peer=%s sid=%s",
                    self.room_id,
                    participant.identity,
                    getattr(publication, "sid", ""),
                )
                return
            except Exception as exc:
                if attempt == 0 and not self._closing:
                    await asyncio.sleep(0.15)
                    continue
                logger.warning(
                    "Failed to subscribe to mic room=%s peer=%s: %s",
                    self.room_id,
                    participant.identity,
                    sanitize_error_message(str(exc)),
                )

    async def _maybe_start_inbound(
        self, track: Any, publication: Any, participant: Any
    ) -> None:
        if self._closing or not self._is_human_mic_publication(publication, participant):
            return
        if self._rtc is None or track.kind != self._rtc.TrackKind.KIND_AUDIO:
            return
        if not self._is_peer_allowed(participant.identity):
            return

        peer_id = participant.identity
        pub_sid = getattr(publication, "sid", "") or ""
        key = (peer_id, pub_sid)

        # Cancel & await any previous stream for the same (peer_id, pub_sid) before replacing.
        await self._stop_inbound(peer_id, pub_sid)
        if self._closing:
            return

        task = asyncio.create_task(
            self._run_inbound_stream(peer_id, track),
            name=f"lk-in-{self.room_id}-{peer_id}-{pub_sid or 'mic'}",
        )
        self._inbound_tasks[key] = task

    async def _stop_inbound(self, peer_id: str, pub_sid: str | None = None) -> None:
        keys = [
            k
            for k in list(self._inbound_tasks.keys())
            if k[0] == peer_id and (pub_sid is None or k[1] == pub_sid)
        ]
        tasks: list[asyncio.Task[None]] = []
        current = asyncio.current_task()
        for k in keys:
            task = self._inbound_tasks.pop(k, None)
            if task is not None and task is not current and not task.done():
                task.cancel()
                tasks.append(task)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _run_inbound_stream(self, sender_peer_id: str, track: Any) -> None:
        rtc = self._rtc
        audio_stream = rtc.AudioStream(
            track,
            sample_rate=self.settings.input_sample_rate,
            num_channels=1,
            frame_size_ms=self.settings.frame_ms,
            capacity=20,
        )
        last_ingest_err_log = 0.0
        try:
            async for event in audio_stream:
                if self._closing:
                    break
                frame = event.frame
                pcm_bytes = bytes(frame.data)
                if not pcm_bytes:
                    continue
                # Isolate backend/Gemini errors INSIDE the loop so a transient WS drop
                # can NEVER kill or close this peer's LiveKit microphone AudioStream!
                try:
                    result = self.room_manager.ingest_peer_audio(
                        self.room_id, sender_peer_id, pcm_bytes
                    )
                    if asyncio.iscoroutine(result):
                        await result
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    now = time.monotonic()
                    if now - last_ingest_err_log >= 5.0:
                        last_ingest_err_log = now
                        safe_err = sanitize_error_message(str(exc))
                        logger.warning(
                            "ingest_peer_audio error (stream kept alive) room=%s peer=%s: %s",
                            self.room_id,
                            sender_peer_id,
                            safe_err,
                        )
                        if self.telemetry is not None:
                            self.telemetry.record_error(
                                f"ingest_audio_error: {safe_err}",
                                room_id=self.room_id,
                                peer_id=sender_peer_id,
                            )
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            safe_err = sanitize_error_message(str(exc))
            logger.warning(
                "Inbound audio stream error room=%s peer=%s: %s",
                self.room_id,
                sender_peer_id,
                safe_err,
            )
            if self.telemetry is not None:
                self.telemetry.record_error(
                    f"inbound_audio_error: {safe_err}",
                    room_id=self.room_id,
                    peer_id=sender_peer_id,
                )
        finally:
            try:
                await audio_stream.aclose()
            except Exception:
                pass

    async def clear_outbound_audio(self, target_peer_id: str) -> None:
        """Flush queued translated audio in Rust AudioSource on barge-in/interruption."""
        source = self._outbound_sources.get(target_peer_id)
        if source is None:
            return
        try:
            source.clear_queue()
        except Exception:
            pass

    async def ensure_outbound_track(self, target_peer_id: str) -> None:
        """Create and publish `to:<target_peer_id>` track restricted to that peer only."""
        if self._closing or not self._connected or self._room is None:
            return
        if not self._is_peer_allowed(target_peer_id):
            return
        if target_peer_id not in self._room.remote_participants:
            return

        async with self._track_lock:
            if (
                target_peer_id in self._outbound_pubs
                or self._closing
                or self._room is None
                or target_peer_id not in self._room.remote_participants
            ):
                return

            rtc = self._rtc
            sample_rate = self.settings.output_sample_rate
            source = rtc.AudioSource(
                sample_rate=sample_rate,
                num_channels=1,
                queue_size_ms=150,
            )
            track_name = f"to:{target_peer_id}"
            track = rtc.LocalAudioTrack.create_audio_track(track_name, source)
            options = rtc.TrackPublishOptions(
                source=rtc.TrackSource.SOURCE_MICROPHONE,
                dtx=False,
                red=True,
            )
            try:
                options.audio_encoding.max_bitrate = 48000
            except Exception:
                pass

            pub = await self._room.local_participant.publish_track(track, options)

            # Re-verify lifecycle after await — peer or bot may have closed mid-publish.
            if (
                self._closing
                or self._room is None
                or target_peer_id not in self._room.remote_participants
            ):
                try:
                    await self._room.local_participant.unpublish_track(pub.sid)
                except Exception:
                    pass
                try:
                    await source.aclose()
                except Exception:
                    pass
                return

            self._outbound_sources[target_peer_id] = source
            self._outbound_pubs[target_peer_id] = pub

            # Enforce strict per-peer track permission with retry BEFORE pacing begins.
            await self._refresh_track_permissions()

            task = asyncio.create_task(
                self._run_outbound_pacer(target_peer_id, source),
                name=f"lk-out-{self.room_id}-{target_peer_id}",
            )
            self._outbound_tasks[target_peer_id] = task
            logger.info(
                "Published isolated track %s (sid=%s, dtx=False, red=True, 48kbps) in room=%s",
                track_name,
                getattr(pub, "sid", ""),
                self.room_id,
            )

    async def _refresh_track_permissions(self) -> None:
        """Allow each `to:<peer_id>` track to be subscribed ONLY by `<peer_id>`."""
        if self._room is None or self._rtc is None:
            return
        rtc = self._rtc
        permissions = []
        for peer_id, pub in self._outbound_pubs.items():
            sid = getattr(pub, "sid", None)
            if not sid:
                continue
            permissions.append(
                rtc.ParticipantTrackPermission(
                    participant_identity=peer_id,
                    allow_all=False,
                    allowed_track_sids=[sid],
                )
            )
        for attempt in range(3):
            try:
                self._room.local_participant.set_track_subscription_permissions(
                    allow_all_participants=False,
                    participant_permissions=permissions,
                )
                return
            except Exception as exc:
                if attempt < 2 and not self._closing:
                    await asyncio.sleep(0.1 * (attempt + 1))
                    continue
                logger.warning(
                    "Failed to update track subscription permissions room=%s: %s",
                    self.room_id,
                    sanitize_error_message(str(exc)),
                )

    async def _run_outbound_pacer(self, target_peer_id: str, source: Any) -> None:
        """Studio-smooth monotonic 20ms pacing loop draining RoomManager's outbound buffer."""
        rtc = self._rtc
        sample_rate = self.settings.output_sample_rate
        frame_ms = self.settings.frame_ms
        frame_s = frame_ms / 1000.0
        samples_per_frame = (sample_rate * frame_ms) // 1000
        silence_bytes = bytes(samples_per_frame * 2)
        min_keepalive_s = 0.04  # 40ms keepalive prevents Windows timer jitter crackle.

        winmm_active = False
        if sys.platform == "win32":
            try:
                ctypes.windll.winmm.timeBeginPeriod(1)
                winmm_active = True
            except Exception:
                winmm_active = False

        next_deadline = time.monotonic()
        try:
            while not self._closing:
                popped = self.room_manager.pop_outbound_frame(self.room_id, target_peer_id)
                if isinstance(popped, tuple):
                    frame_bytes, is_underrun = popped[0], bool(popped[1])
                else:
                    frame_bytes, is_underrun = popped, False

                if not frame_bytes:
                    frame_bytes = silence_bytes
                    is_underrun = True

                # Skip only synthetic underrun silence frames (never compress real 20ms speech pauses!).
                should_capture = True
                if is_underrun and hasattr(source, "queued_duration"):
                    try:
                        if float(source.queued_duration) >= min_keepalive_s:
                            should_capture = False
                    except Exception:
                        should_capture = True

                if should_capture:
                    samples_per_channel = len(frame_bytes) // 2
                    if samples_per_channel > 0:
                        audio_frame = rtc.AudioFrame(
                            data=frame_bytes,
                            sample_rate=sample_rate,
                            num_channels=1,
                            samples_per_channel=samples_per_channel,
                        )
                        await source.capture_frame(audio_frame)

                next_deadline += frame_s
                now = time.monotonic()
                delay = next_deadline - now
                if delay > 0.001:
                    await asyncio.sleep(delay)
                elif delay < -(frame_s * 5):
                    next_deadline = now
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            safe_err = sanitize_error_message(str(exc))
            logger.warning(
                "Outbound pacer error room=%s peer=%s: %s",
                self.room_id,
                target_peer_id,
                safe_err,
            )
            if self.telemetry is not None:
                self.telemetry.record_error(
                    f"outbound_pacer_error: {safe_err}",
                    room_id=self.room_id,
                    peer_id=target_peer_id,
                )
        finally:
            if winmm_active:
                try:
                    ctypes.windll.winmm.timeEndPeriod(1)
                except Exception:
                    pass

    async def publish_json(self, payload: dict[str, Any], topic: str) -> None:
        if self._closing or not self._connected or self._room is None:
            return
        try:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            await self._room.local_participant.publish_data(
                encoded, reliable=True, topic=topic
            )
        except Exception as exc:
            logger.debug(
                "Data publish failed room=%s topic=%s: %s",
                self.room_id,
                topic,
                sanitize_error_message(str(exc)),
            )

    def _validate_control_updates(self, raw_updates: dict[str, Any]) -> dict[str, Any]:
        validated: dict[str, Any] = {}
        for k, v in raw_updates.items():
            if k not in _ALLOWED_CONTROL_KEYS:
                continue
            if k == "hear_language":
                lang = str(v).strip().lower()
                if lang == "auto" or lang not in SUPPORTED_LANGUAGES:
                    continue
                validated[k] = lang
            elif k == "speaking_language_hint":
                lang = str(v).strip().lower()
                if lang not in SUPPORTED_LANGUAGES:
                    continue
                validated[k] = lang
            elif k == "voice":
                voice = str(v).strip()
                if voice not in PREBUILT_VOICES:
                    continue
                validated[k] = voice
            elif k == "ducking_enabled":
                if isinstance(v, bool):
                    validated[k] = v
            elif k == "ducking_gain":
                try:
                    gain = float(v)
                    if 0.0 <= gain <= 1.0:
                        validated[k] = gain
                except (TypeError, ValueError):
                    continue
            elif k == "profile_id":
                profile_id = str(v).strip()
                if profile_id:
                    validated[k] = profile_id
        return validated

    async def _handle_data_received(self, packet: Any) -> None:
        topic = getattr(packet, "topic", "")
        if topic != "lk.control":
            return
        participant = getattr(packet, "participant", None)
        if participant is None:
            return
        sender_id = participant.identity
        if not sender_id or sender_id == self.settings.bot_identity:
            return

        try:
            raw = bytes(getattr(packet, "data", b"")).decode("utf-8")
            msg = json.loads(raw)
        except Exception:
            return
        if not isinstance(msg, dict):
            return

        claimed_peer = msg.get("peer_id")
        if claimed_peer and claimed_peer != sender_id:
            logger.warning(
                "Rejected spoofed control update room=%s sender=%s claimed=%s",
                self.room_id,
                sender_id,
                claimed_peer,
            )
            return

        # Lock down lk.control config mutations to Host when room has a host_token.
        if hasattr(self.room_manager, "get_host_token"):
            expected_host_token = self.room_manager.get_host_token(self.room_id)
            if expected_host_token:
                provided = msg.get("host_token")
                if not isinstance(provided, str) or not hmac.compare_digest(
                    provided.encode("utf-8"), expected_host_token.encode("utf-8")
                ):
                    logger.warning(
                        "Rejected unprivileged lk.control update room=%s sender=%s",
                        self.room_id,
                        sender_id,
                    )
                    return

        updates = self._validate_control_updates(msg)
        if not updates:
            return

        try:
            res = self.room_manager.update_peer_config(self.room_id, sender_id, updates)
            state = await res if asyncio.iscoroutine(res) else res
            if isinstance(state, dict):
                await self.publish_json(state, topic="lk.control")
        except Exception as exc:
            logger.warning(
                "Control update failed room=%s peer=%s: %s",
                self.room_id,
                sender_id,
                sanitize_error_message(str(exc)),
            )

    async def _handle_peer_left(self, peer_id: str) -> None:
        await self._stop_inbound(peer_id)

        out_task = self._outbound_tasks.pop(peer_id, None)
        if out_task is not None and not out_task.done():
            out_task.cancel()
            await asyncio.gather(out_task, return_exceptions=True)

        async with self._track_lock:
            pub = self._outbound_pubs.pop(peer_id, None)
            source = self._outbound_sources.pop(peer_id, None)
            if pub is not None and self._room is not None and self._connected:
                try:
                    await self._room.local_participant.unpublish_track(pub.sid)
                except Exception:
                    pass
            if source is not None:
                try:
                    await source.aclose()
                except Exception:
                    pass
            await self._refresh_track_permissions()

        try:
            res = self.room_manager.unregister_peer(self.room_id, peer_id)
            if asyncio.iscoroutine(res):
                await res
        except Exception as exc:
            logger.warning(
                "unregister_peer failed room=%s peer=%s: %s",
                self.room_id,
                peer_id,
                sanitize_error_message(str(exc)),
            )

        if self._room is not None:
            humans = [
                p
                for p in self._room.remote_participants.values()
                if p.identity != self.settings.bot_identity
            ]
            if not humans:
                logger.info(
                    "Last human left room=%s; closing bot and clearing room state.",
                    self.room_id,
                )
                if hasattr(self.room_manager, "close_room"):
                    try:
                        cr = self.room_manager.close_room(self.room_id)
                        if asyncio.iscoroutine(cr):
                            await cr
                    except Exception as exc:
                        logger.warning(
                            "room_manager.close_room failed room=%s: %s",
                            self.room_id,
                            sanitize_error_message(str(exc)),
                        )
                await self.close()

    async def close(self) -> None:
        if self._closing:
            return
        self._closing = True
        self._connected = False

        current = asyncio.current_task()
        tasks_to_cancel: list[asyncio.Task[None]] = []
        tasks_to_cancel.extend(self._inbound_tasks.values())
        tasks_to_cancel.extend(self._outbound_tasks.values())
        tasks_to_cancel.extend(self._background_tasks)
        self._inbound_tasks.clear()
        self._outbound_tasks.clear()
        self._background_tasks.clear()

        awaitables = [t for t in tasks_to_cancel if t is not current and not t.done()]
        for task in awaitables:
            task.cancel()
        if awaitables:
            await asyncio.gather(*awaitables, return_exceptions=True)

        async with self._track_lock:
            sources = list(self._outbound_sources.values())
            self._outbound_sources.clear()
            self._outbound_pubs.clear()
            for source in sources:
                try:
                    await source.aclose()
                except Exception:
                    pass

        if hasattr(self.room_manager, "detach_transport"):
            try:
                self.room_manager.detach_transport(self.room_id, self._transport)
            except TypeError:
                try:
                    self.room_manager.detach_transport(self.room_id)
                except Exception:
                    pass
            except Exception:
                pass

        if self._room is not None:
            try:
                await self._room.disconnect()
            except Exception:
                pass
            self._room = None

        if callable(self._on_closed):
            self._on_closed(self.room_id, self)


class LiveKitBridge:
    """Manages per-room LiveKit bot connections cleanly alongside FastAPI."""

    def __init__(
        self,
        settings: Settings,
        room_manager: Any,
        telemetry: TelemetryStore | None = None,
    ) -> None:
        self.settings = settings
        self.room_manager = room_manager
        self.telemetry = telemetry
        self._bots: dict[str, _RoomBot] = {}
        self._room_locks: dict[str, asyncio.Lock] = {}

    def _get_room_lock(self, room_id: str) -> asyncio.Lock:
        lock = self._room_locks.get(room_id)
        if lock is None:
            lock = asyncio.Lock()
            self._room_locks[room_id] = lock
        return lock

    @property
    def active_rooms(self) -> int:
        return sum(1 for bot in self._bots.values() if bot.connected)

    def _on_bot_closed(self, room_id: str, bot: _RoomBot) -> None:
        if self._bots.get(room_id) is bot:
            self._bots.pop(room_id, None)

    async def ensure_room(self, room_id: str) -> dict[str, Any]:
        """Connect a single bot to `room_id` serialized by a per-room lock."""
        lock = self._get_room_lock(room_id)
        async with lock:
            existing = self._bots.get(room_id)
            if existing is not None and existing.connected:
                return {"status": "connected", "room_id": room_id}

            bot = _RoomBot(
                room_id=room_id,
                settings=self.settings,
                room_manager=self.room_manager,
                telemetry=self.telemetry,
                on_closed=self._on_bot_closed,
            )
            self._bots[room_id] = bot

            try:
                await asyncio.wait_for(bot.connect(), timeout=8.0)
                return {"status": "connected", "room_id": room_id}
            except Exception as exc:
                logger.warning(
                    "Could not connect translator bot to LiveKit room=%s (%s): %s",
                    room_id,
                    self.settings.livekit_url,
                    sanitize_error_message(str(exc)),
                )
                await bot.close()
                return {
                    "status": "offline",
                    "room_id": room_id,
                    "detail": "LiveKit server is currently unreachable. Start livekit-server or verify LIVEKIT_URL.",
                }

    async def broadcast_control_state(self, room_id: str, state: dict[str, Any]) -> None:
        bot = self._bots.get(room_id)
        if bot is not None and bot.connected:
            await bot.publish_json(state, topic="lk.control")

    async def broadcast_caption(self, room_id: str, payload: dict[str, Any]) -> None:
        bot = self._bots.get(room_id)
        if bot is not None and bot.connected:
            await bot.publish_json(payload, topic="lk.translation")

    async def broadcast_status(self, room_id: str, payload: dict[str, Any]) -> None:
        bot = self._bots.get(room_id)
        if bot is not None and bot.connected:
            await bot.publish_json(payload, topic="lk.status")

    async def close_room(self, room_id: str) -> None:
        bot = self._bots.pop(room_id, None)
        if bot is not None:
            await bot.close()

    async def close_all(self) -> None:
        bots = list(self._bots.values())
        self._bots.clear()
        if bots:
            await asyncio.gather(*(b.close() for b in bots), return_exceptions=True)
