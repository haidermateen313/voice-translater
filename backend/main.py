"""FastAPI server for the Real-Time Voice Translator demo and control plane."""

from __future__ import annotations

import asyncio
import datetime
import hmac
import logging
import re
import secrets
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.config import (
    PREBUILT_VOICES,
    SUPPORTED_LANGUAGES,
    Settings,
    get_settings,
)
from backend.livekit_bridge import LiveKitBridge
from backend.profile_store import Profile, ProfileStore
from backend.room_manager import PeerConfig, RoomManager
from backend.telemetry import TelemetryStore

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_FRONTEND_DIR = _PROJECT_ROOT / "frontend"
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,63}\Z")

_TOKEN_RATE_LIMIT_MAX = 20
_TOKEN_RATE_LIMIT_WINDOW_S = 60.0
_RATE_LIMIT_MAX_KEYS = 2048

MIX_PRESETS: list[int] = [0, 1, 5, 10, 12]
LATENCY_PRESETS: list[dict[str, Any]] = [
    {"id": "instant", "label": "Instant", "ms": 150},
    {"id": "fast", "label": "Fast", "ms": 250},
    {"id": "balanced", "label": "Balanced", "ms": 400},
    {"id": "patient", "label": "Patient", "ms": 650},
]


class _SlidingWindowRateLimiter:
    """Bounded per-IP in-memory sliding-window rate limiter for `/api/token`."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        max_keys: int = _RATE_LIMIT_MAX_KEYS,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_keys = max_keys
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._last_sweep = time.monotonic()

    def _evict_stale(self, cutoff: float, now: float) -> None:
        if now - self._last_sweep < 30.0 and len(self._hits) < self.max_keys:
            return
        self._last_sweep = now
        stale_keys = [
            key
            for key, bucket in self._hits.items()
            if not bucket or bucket[-1] < cutoff
        ]
        for key in stale_keys:
            self._hits.pop(key, None)
        if len(self._hits) > self.max_keys:
            # Drop oldest entries if still over cap.
            overflow = len(self._hits) - self.max_keys
            for key in list(self._hits.keys())[:overflow]:
                self._hits.pop(key, None)

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        self._evict_stale(cutoff, now)
        bucket = self._hits[key]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(now)
        return True


class TokenRequest(BaseModel):
    room_id: str = Field(min_length=1, max_length=64)
    display_name: str = Field(default="Guest", min_length=1, max_length=64)
    peer_id: str | None = Field(default=None, max_length=64)
    role: Literal["host", "guest"] = "host"
    hear_language: str = Field(default="en", min_length=2, max_length=12)
    voice: str = Field(default="auto", min_length=1, max_length=32)
    profile_id: str = Field(default="default_client_call", min_length=1, max_length=64)
    ducking_enabled: bool = False
    ducking_gain: float | None = Field(default=None, ge=0.0, le=0.5)
    speaking_language_hint: str = Field(default="auto", min_length=2, max_length=12)
    access_code: str | None = None


class HostControlsRequest(BaseModel):
    host_hear_language: str | None = None
    guest_hear_language: str | None = None
    profile_id: str | None = None
    voice: str | None = None
    ducking_enabled: bool | None = None
    ducking_gain: float | None = Field(default=None, ge=0.0, le=0.5)
    vad_silence_duration_ms: int | None = Field(default=None, ge=100, le=2000)
    access_code: str | None = None
    host_token: str | None = None


class RoomConfigUpdateRequest(BaseModel):
    peer_id: str = Field(min_length=1, max_length=64)
    hear_language: str | None = None
    voice: str | None = None
    profile_id: str | None = None
    ducking_enabled: bool | None = None
    ducking_gain: float | None = Field(default=None, ge=0.0, le=1.0)
    speaking_language_hint: str | None = None
    access_code: str | None = None


def _sanitize_slug(raw: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw.strip().lower()).strip("-")
    if not cleaned:
        return fallback
    return cleaned[:40]


def _mint_livekit_token(
    settings: Settings,
    room_id: str,
    identity: str,
    display_name: str,
) -> str:
    from livekit import api

    grants = api.VideoGrants(
        room_join=True,
        room=room_id,
        can_publish=True,
        can_subscribe=True,
        can_publish_data=True,
    )
    return (
        api.AccessToken(settings.livekit_api_key, settings.livekit_api_secret)
        .with_identity(identity)
        .with_name(display_name)
        .with_ttl(datetime.timedelta(minutes=30))
        .with_grants(grants)
        .to_jwt()
    )


def create_app(
    settings: Settings | None = None,
    profile_store: ProfileStore | None = None,
    telemetry: TelemetryStore | None = None,
    room_manager: RoomManager | None = None,
    livekit_bridge: LiveKitBridge | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or get_settings()
    profiles = profile_store or ProfileStore(cfg.profiles_dir)
    metrics = telemetry or TelemetryStore(
        cfg.logs_dir,
        enable_transcript_logging=cfg.enable_transcript_logging,
    )
    manager = room_manager or RoomManager(cfg, profiles, metrics)
    bridge = livekit_bridge or LiveKitBridge(cfg, manager, metrics)
    token_limiter = _SlidingWindowRateLimiter(
        max_requests=_TOKEN_RATE_LIMIT_MAX,
        window_seconds=_TOKEN_RATE_LIMIT_WINDOW_S,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        await bridge.close_all()

    app = FastAPI(
        title="Real-Time Voice Translator",
        version="0.2.0",
        lifespan=lifespan,
    )

    app.state.settings = cfg
    app.state.profile_store = profiles
    app.state.telemetry = metrics
    app.state.room_manager = manager
    app.state.livekit_bridge = bridge

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list,
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Access-Code"],
    )

    async def require_access_code(
        request: Request,
        x_access_code: str | None = Header(default=None, alias="X-Access-Code"),
        access_code_query: str | None = Query(default=None, alias="access_code"),
    ) -> None:
        expected = cfg.app_access_code
        if not expected:
            return

        provided = x_access_code or access_code_query
        if not provided and request.method in {"POST", "PUT", "PATCH"}:
            try:
                body = await request.json()
                if isinstance(body, dict) and isinstance(body.get("access_code"), str):
                    provided = body["access_code"]
            except Exception:
                pass

        if not provided or not hmac.compare_digest(
            provided.encode("utf-8"), expected.encode("utf-8")
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing access code.",
            )

    def _validate_profile_exists(profile_id: str) -> str:
        cleaned = profile_id.strip()
        # Allow fallback default_client_call when profiles dir is empty (e.g. fresh temp tests).
        try:
            existing = profiles.get_profile(cleaned)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if existing is None and cleaned != "default_client_call":
            raise HTTPException(status_code=400, detail=f"Profile not found: {cleaned}")
        return cleaned

    @app.get("/favicon.ico", include_in_schema=False)
    async def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        parsed = urlparse(cfg.livekit_url)
        return {
            "status": "ok",
            "duplex_mode": cfg.duplex_mode,
            "swap_mode": cfg.swap_mode,
            "gemini_key_configured": bool(cfg.gemini_api_key.strip()),
            "livekit_url_scheme": parsed.scheme or "unknown",
            "auth_required": bool(cfg.app_access_code),
            "active_rooms": bridge.active_rooms,
        }

    @app.get("/api/languages")
    async def list_languages() -> dict[str, Any]:
        return {"languages": SUPPORTED_LANGUAGES}

    @app.get("/api/voices")
    async def list_voices() -> dict[str, Any]:
        return {
            "voices": PREBUILT_VOICES,
            "default": "auto",
            "note": "'auto' omits speech_config for default instant voice replication.",
        }

    @app.get("/api/presets")
    async def list_presets() -> dict[str, Any]:
        return {
            "mix_presets": MIX_PRESETS,
            "latency_presets": LATENCY_PRESETS,
            "default_vad_silence_duration_ms": cfg.vad_silence_duration_ms,
        }

    @app.get("/api/profiles")
    async def list_profiles() -> dict[str, Any]:
        items = [p.model_dump() for p in profiles.list_profiles()]
        return {"profiles": items}

    @app.get("/api/profiles/{profile_id}")
    async def get_profile(profile_id: str) -> dict[str, Any]:
        try:
            item = profiles.get_profile(profile_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if item is None:
            raise HTTPException(status_code=404, detail="Profile not found.")
        return item.model_dump()

    @app.post("/api/profiles", status_code=201, dependencies=[Depends(require_access_code)])
    async def create_profile(profile: Profile) -> dict[str, Any]:
        try:
            saved = profiles.upsert_profile(profile)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return saved.model_dump()

    @app.put("/api/profiles/{profile_id}", dependencies=[Depends(require_access_code)])
    async def update_profile(profile_id: str, profile: Profile) -> dict[str, Any]:
        if profile.id != profile_id:
            raise HTTPException(
                status_code=400,
                detail="Payload profile id must match URL profile_id.",
            )
        try:
            saved = profiles.upsert_profile(profile)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return saved.model_dump()

    @app.delete("/api/profiles/{profile_id}", dependencies=[Depends(require_access_code)])
    async def delete_profile(profile_id: str) -> dict[str, Any]:
        try:
            deleted = profiles.delete_profile(profile_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="Profile not found.")
        return {"deleted": True, "id": profile_id}

    @app.post("/api/token", dependencies=[Depends(require_access_code)])
    async def issue_token(payload: TokenRequest, request: Request) -> dict[str, Any]:
        client_ip = request.client.host if request.client else "unknown"
        if not token_limiter.allow(client_ip):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many token requests. Please wait a moment and try again.",
            )

        room_id = payload.room_id.strip()
        if not _SAFE_ID_RE.match(room_id):
            raise HTTPException(status_code=400, detail="Invalid room_id.")

        peer_id = (
            payload.peer_id.strip()
            if payload.peer_id and payload.peer_id.strip()
            else f"{_sanitize_slug(payload.display_name, 'peer')}-{secrets.token_hex(4)}"
        )
        if not _SAFE_ID_RE.match(peer_id) or peer_id == cfg.bot_identity:
            raise HTTPException(status_code=400, detail="Invalid or reserved peer_id.")

        hear_lang = payload.hear_language.strip().lower()
        if hear_lang == "auto" or hear_lang not in SUPPORTED_LANGUAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported or non-concrete hear_language: {hear_lang}",
            )

        speaking_hint = payload.speaking_language_hint.strip().lower()
        if speaking_hint not in SUPPORTED_LANGUAGES:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported speaking_language_hint: {speaking_hint}",
            )

        voice = payload.voice.strip()
        if voice not in PREBUILT_VOICES:
            raise HTTPException(status_code=400, detail=f"Unsupported voice: {voice}")

        profile_id = _validate_profile_exists(payload.profile_id)

        ducking_gain = (
            cfg.default_ducking_level
            if payload.ducking_gain is None
            else float(payload.ducking_gain)
        )

        peer_config = PeerConfig(
            peer_id=peer_id,
            display_name=payload.display_name.strip(),
            role=payload.role,
            hear_language=hear_lang,
            voice=voice,
            profile_id=profile_id,
            ducking_enabled=payload.ducking_enabled,
            ducking_gain=ducking_gain,
            speaking_language_hint=speaking_hint,
        )

        manager.get_or_create_room(room_id)
        try:
            staged = manager.stage_peer(room_id, peer_config)
            if asyncio.iscoroutine(staged):
                await staged
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            token = _mint_livekit_token(cfg, room_id, peer_id, peer_config.display_name)
        except Exception as exc:
            logger.exception("Failed to mint LiveKit AccessToken")
            raise HTTPException(
                status_code=500,
                detail="Failed to mint LiveKit token. Check livekit-api and server keys.",
            ) from exc

        bot_status = await bridge.ensure_room(room_id)
        public_livekit_url = getattr(cfg, "livekit_public_url", "").strip() or cfg.livekit_url

        response: dict[str, Any] = {
            "token": token,
            "livekit_url": public_livekit_url,
            "room_id": room_id,
            "peer_id": peer_id,
            "role": payload.role,
            "bot_identity": cfg.bot_identity,
            "expected_audio_track": f"to:{peer_id}",
            "bot_status": bot_status,
            "duplex_mode": cfg.duplex_mode,
            "swap_mode": cfg.swap_mode,
        }
        if payload.role == "host" and hasattr(manager, "get_host_token"):
            host_token = manager.get_host_token(room_id)
            if host_token:
                response["host_token"] = host_token
        return response

    @app.get("/api/room/{room_id}/state", dependencies=[Depends(require_access_code)])
    async def get_room_state(room_id: str) -> dict[str, Any]:
        if not _SAFE_ID_RE.match(room_id):
            raise HTTPException(status_code=400, detail="Invalid room_id.")
        return manager.get_room_state(room_id)

    @app.post("/api/room/{room_id}/config", dependencies=[Depends(require_access_code)])
    async def update_room_config(
        room_id: str, payload: RoomConfigUpdateRequest
    ) -> dict[str, Any]:
        if not _SAFE_ID_RE.match(room_id):
            raise HTTPException(status_code=400, detail="Invalid room_id.")

        updates: dict[str, Any] = {}
        if payload.hear_language is not None:
            lang = payload.hear_language.strip().lower()
            if lang == "auto" or lang not in SUPPORTED_LANGUAGES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported or non-concrete hear_language: {lang}",
                )
            updates["hear_language"] = lang
        if payload.voice is not None:
            voice = payload.voice.strip()
            if voice not in PREBUILT_VOICES:
                raise HTTPException(status_code=400, detail=f"Unsupported voice: {voice}")
            updates["voice"] = voice
        if payload.profile_id is not None:
            updates["profile_id"] = _validate_profile_exists(payload.profile_id)
        if payload.ducking_enabled is not None:
            updates["ducking_enabled"] = payload.ducking_enabled
        if payload.ducking_gain is not None:
            updates["ducking_gain"] = float(payload.ducking_gain)
        if payload.speaking_language_hint is not None:
            hint = payload.speaking_language_hint.strip().lower()
            if hint not in SUPPORTED_LANGUAGES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsupported speaking_language_hint: {hint}",
                )
            updates["speaking_language_hint"] = hint

        if not updates:
            state = manager.get_room_state(room_id)
            if not state.get("peers") and not state.get("pending_peer_ids"):
                raise HTTPException(status_code=404, detail="Room not found.")
            return state

        try:
            res = manager.update_peer_config(room_id, payload.peer_id, updates)
            state = await res if asyncio.iscoroutine(res) else res
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Room or peer not found.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # RoomManager.update_peer_config already broadcasts via attached RoomTransport;
        # only invoke bridge fallback when no transport is attached (avoids duplicate lk.control).
        room_obj = getattr(manager, "_rooms", {}).get(room_id)
        if isinstance(state, dict) and (room_obj is None or room_obj.transport is None):
            await bridge.broadcast_control_state(room_id, state)
        return state

    @app.post("/api/room/{room_id}/host-controls", dependencies=[Depends(require_access_code)])
    async def update_host_controls(
        room_id: str,
        payload: HostControlsRequest,
        x_host_token: str | None = Header(default=None, alias="X-Host-Token"),
    ) -> dict[str, Any]:
        if not _SAFE_ID_RE.match(room_id):
            raise HTTPException(status_code=400, detail="Invalid room_id.")

        expected_host_token = (
            manager.get_host_token(room_id) if hasattr(manager, "get_host_token") else None
        )
        if expected_host_token:
            provided = x_host_token or payload.host_token
            if not provided or not hmac.compare_digest(
                provided.encode("utf-8"), expected_host_token.encode("utf-8")
            ):
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail="Host token required to modify room controls.",
                )

        updates: dict[str, Any] = {}
        for field in ("host_hear_language", "guest_hear_language"):
            raw_lang = getattr(payload, field)
            if raw_lang is not None:
                lang = raw_lang.strip().lower()
                if lang == "auto" or lang not in SUPPORTED_LANGUAGES:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unsupported or non-concrete {field}: {lang}",
                    )
                updates[field] = lang
        if payload.voice is not None:
            voice = payload.voice.strip()
            if voice not in PREBUILT_VOICES:
                raise HTTPException(status_code=400, detail=f"Unsupported voice: {voice}")
            updates["voice"] = voice
        if payload.profile_id is not None:
            updates["profile_id"] = _validate_profile_exists(payload.profile_id)
        if payload.ducking_enabled is not None:
            updates["ducking_enabled"] = payload.ducking_enabled
        if payload.ducking_gain is not None:
            updates["ducking_gain"] = float(payload.ducking_gain)
            if payload.ducking_enabled is None:
                updates["ducking_enabled"] = float(payload.ducking_gain) > 0.0
        if payload.vad_silence_duration_ms is not None:
            updates["vad_silence_duration_ms"] = int(payload.vad_silence_duration_ms)

        if not updates:
            return manager.get_room_state(room_id)

        try:
            res = manager.update_room_controls(room_id, updates)
            state = await res if asyncio.iscoroutine(res) else res
        except KeyError as exc:
            raise HTTPException(status_code=404, detail="Room not found.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        room_obj = getattr(manager, "_rooms", {}).get(room_id)
        if isinstance(state, dict) and (room_obj is None or room_obj.transport is None):
            await bridge.broadcast_control_state(room_id, state)
        return state

    @app.get("/api/metrics", dependencies=[Depends(require_access_code)])
    async def get_metrics() -> dict[str, Any]:
        return metrics.summary()

    if _FRONTEND_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_FRONTEND_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_index() -> Any:
            index_file = _FRONTEND_DIR / "index.html"
            if not index_file.is_file():
                return JSONResponse({"status": "ok", "ui": "missing"})
            return FileResponse(str(index_file))

    return app


app = create_app()
