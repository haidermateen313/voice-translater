"""API tests for FastAPI control plane, auth, CORS, and LiveKit VideoGrants."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from backend.profile_store import ProfileStore
from backend.room_manager import RoomManager
from backend.telemetry import TelemetryStore


SECRET_GEMINI_KEY = "AIza-SUPER-SECRET-TEST-KEY-DO-NOT-LEAK"
TEST_ACCESS_CODE = "test-passcode-123"


class FakeLiveKitBridge:
    """In-memory stub for LiveKitBridge so API tests run without LiveKit server."""

    def __init__(self, bot_status: dict[str, Any] | None = None) -> None:
        self.bot_status = bot_status or {"status": "offline", "detail": "stubbed offline"}
        self.ensured_rooms: list[str] = []
        self.broadcast_states: list[tuple[str, dict[str, Any]]] = []
        self.closed = False

    @property
    def active_rooms(self) -> int:
        return len(set(self.ensured_rooms))

    async def ensure_room(self, room_id: str) -> dict[str, Any]:
        self.ensured_rooms.append(room_id)
        return {"room_id": room_id, **self.bot_status}

    async def broadcast_control_state(self, room_id: str, state: dict[str, Any]) -> None:
        self.broadcast_states.append((room_id, state))

    async def broadcast_caption(self, room_id: str, payload: dict[str, Any]) -> None:
        return None

    async def close_all(self) -> None:
        self.closed = True


def _decode_jwt_payload(token: str) -> dict[str, Any]:
    parts = token.split(".")
    assert len(parts) == 3, "Expected 3-part JWT"
    payload_b64 = parts[1] + "=" * (-len(parts[1]) % 4)
    return json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8"))


def _make_client(tmp_path: Path, access_code: str = TEST_ACCESS_CODE) -> tuple[TestClient, FakeLiveKitBridge]:
    settings = Settings(
        _env_file=None,
        gemini_api_key=SECRET_GEMINI_KEY,
        livekit_url="ws://127.0.0.1:7880",
        livekit_api_key="test-lk-key",
        livekit_api_secret="test-lk-secret-which-is-at-least-32-chars-long",
        app_access_code=access_code,
        cors_origins="https://allowed.example.com,http://localhost:8000",
        duplex_mode="half_duplex",
        swap_mode="hard_swap",
        profiles_dir=str(tmp_path / "profiles"),
        logs_dir=str(tmp_path / "logs"),
    )
    profiles = ProfileStore(settings.profiles_dir)
    telemetry = TelemetryStore(settings.logs_dir, enable_transcript_logging=False)
    manager = RoomManager(settings, profiles, telemetry)
    bridge = FakeLiveKitBridge()
    app = create_app(
        settings=settings,
        profile_store=profiles,
        telemetry=telemetry,
        room_manager=manager,
        livekit_bridge=bridge,
    )
    return TestClient(app), bridge


def test_health_and_metadata_never_leak_secrets(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)

    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["duplex_mode"] == "half_duplex"
    assert body["swap_mode"] == "hard_swap"
    assert body["gemini_key_configured"] is True
    assert body["livekit_url_scheme"] == "ws"
    assert body["auth_required"] is True
    assert SECRET_GEMINI_KEY not in resp.text

    # Check security headers & favicon 204
    assert resp.headers.get("x-content-type-options") == "nosniff"
    assert resp.headers.get("x-frame-options") == "DENY"
    assert resp.headers.get("referrer-policy") == "no-referrer"
    fav = client.get("/favicon.ico")
    assert fav.status_code == 204

    langs = client.get("/api/languages")
    assert langs.status_code == 200
    assert "ur" in langs.json()["languages"]
    assert "en" in langs.json()["languages"]

    voices = client.get("/api/voices")
    assert voices.status_code == 200
    assert "auto" in voices.json()["voices"]


def test_profiles_crud_and_auth(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    profile_payload = {
        "id": "acme_usa",
        "name": "Acme Corp USA",
        "description": "Weekly sprint review call",
        "tone_notes": "Crisp professional American English",
        "preserve_terms": ["API", "invoice", "milestone"],
        "glossary": [{"source": "بل", "target": "invoice"}],
        "direction_rules": {"en": "Use US business English."},
    }

    # Unauthenticated create must fail with 401
    unauth = client.post("/api/profiles", json=profile_payload)
    assert unauth.status_code == 401

    headers = {"X-Access-Code": TEST_ACCESS_CODE}
    created = client.post("/api/profiles", json=profile_payload, headers=headers)
    assert created.status_code == 201
    assert created.json()["id"] == "acme_usa"

    listed = client.get("/api/profiles")
    assert listed.status_code == 200
    assert any(p["id"] == "acme_usa" for p in listed.json()["profiles"])

    fetched = client.get("/api/profiles/acme_usa")
    assert fetched.status_code == 200
    assert fetched.json()["name"] == "Acme Corp USA"

    # Unauthenticated update must fail
    assert client.put("/api/profiles/acme_usa", json=profile_payload).status_code == 401

    profile_payload["name"] = "Acme Corp Updated"
    updated = client.put("/api/profiles/acme_usa", json=profile_payload, headers=headers)
    assert updated.status_code == 200
    assert updated.json()["name"] == "Acme Corp Updated"

    # Path mismatch rejected
    bad_put = client.put("/api/profiles/other_id", json=profile_payload, headers=headers)
    assert bad_put.status_code == 400

    # Delete requires auth
    assert client.delete("/api/profiles/acme_usa").status_code == 401
    deleted = client.delete("/api/profiles/acme_usa", headers=headers)
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert client.get("/api/profiles/acme_usa").status_code == 404


def test_token_auth_video_grants_and_no_secret_leak(tmp_path: Path) -> None:
    client, bridge = _make_client(tmp_path)

    req_body = {
        "room_id": "client-room-42",
        "display_name": "Mateen",
        "peer_id": "mateen-laptop",
        "hear_language": "ur",
        "voice": "auto",
        "profile_id": "default_client_call",
        "ducking_enabled": True,
    }

    # Missing access code -> 401
    assert client.post("/api/token", json=req_body).status_code == 401

    # Wrong access code -> 401
    assert (
        client.post("/api/token", json=req_body, headers={"X-Access-Code": "wrong"}).status_code
        == 401
    )

    # Valid access code via header -> 200 with valid VideoGrants JWT
    resp = client.post(
        "/api/token",
        json=req_body,
        headers={"X-Access-Code": TEST_ACCESS_CODE},
    )
    assert resp.status_code == 200
    assert SECRET_GEMINI_KEY not in resp.text

    data = resp.json()
    assert data["room_id"] == "client-room-42"
    assert data["peer_id"] == "mateen-laptop"
    assert data["expected_audio_track"] == "to:mateen-laptop"
    assert data["bot_status"]["status"] == "offline"
    assert "client-room-42" in bridge.ensured_rooms

    claims = _decode_jwt_payload(data["token"])
    assert claims["sub"] == "mateen-laptop"
    assert claims["name"] == "Mateen"
    video_grants = claims["video"]
    assert video_grants["roomJoin"] is True
    assert video_grants["room"] == "client-room-42"
    assert video_grants["canPublish"] is True
    assert video_grants["canSubscribe"] is True
    assert video_grants["canPublishData"] is True

    # Auto-generated peer_id + rejecting hear_language="auto" & missing profile_id
    bad_auto = {**req_body, "peer_id": "auto-lang-peer", "hear_language": "auto"}
    assert client.post("/api/token", json=bad_auto, headers={"X-Access-Code": TEST_ACCESS_CODE}).status_code == 400

    bad_prof = {**req_body, "peer_id": "bad-prof-peer", "profile_id": "does_not_exist"}
    assert client.post("/api/token", json=bad_prof, headers={"X-Access-Code": TEST_ACCESS_CODE}).status_code == 400

    # Access code supplied inside JSON body is also accepted
    body_auth = {**req_body, "peer_id": "client-usa", "access_code": TEST_ACCESS_CODE}
    resp2 = client.post("/api/token", json=body_auth)
    assert resp2.status_code == 200


def test_room_state_config_and_metrics(tmp_path: Path) -> None:
    client, bridge = _make_client(tmp_path)
    headers = {"X-Access-Code": TEST_ACCESS_CODE}

    join_resp = client.post(
        "/api/token",
        json={
            "room_id": "room-cfg",
            "display_name": "Host",
            "peer_id": "peer-a",
            "hear_language": "ur",
            "voice": "auto",
            "profile_id": "default_client_call",
            "ducking_enabled": False,
        },
        headers=headers,
    )
    assert join_resp.status_code == 200

    # Token minting stages peer as pending (NOT active until LiveKit connects!)
    staged_state = client.get("/api/room/room-cfg/state", headers=headers)
    assert staged_state.status_code == 200
    assert "peer-a" not in staged_state.json()["peers"]
    assert "peer-a" in staged_state.json().get("pending_peer_ids", [])

    # Config update requires auth and works cleanly while peer is pending or active
    cfg_payload = {
        "peer_id": "peer-a",
        "hear_language": "ja",
        "voice": "Kore",
        "ducking_enabled": True,
        "ducking_gain": 0.15,
    }
    assert client.post("/api/room/room-cfg/config", json=cfg_payload).status_code == 401

    upd = client.post("/api/room/room-cfg/config", json=cfg_payload, headers=headers)
    assert upd.status_code == 200
    assert len(bridge.broadcast_states) == 1

    # Promote peer to connected as LiveKitBridge does on participant_connected
    client.app.state.room_manager.mark_peer_connected("room-cfg", "peer-a", "Host")

    # Room state requires auth when APP_ACCESS_CODE is configured
    assert client.get("/api/room/room-cfg/state").status_code == 401
    state_resp = client.get("/api/room/room-cfg/state", headers=headers)
    assert state_resp.status_code == 200
    state_json = state_resp.json()
    assert state_json["room_id"] == "room-cfg"
    peers = state_json["peers"]
    assert "peer-a" in peers
    assert peers["peer-a"]["hear_language"] == "ja"
    assert peers["peer-a"]["voice"] == "Kore"
    assert peers["peer-a"]["ducking_enabled"] is True

    # Metrics require auth when APP_ACCESS_CODE is configured
    assert client.get("/api/metrics").status_code == 401
    metrics_resp = client.get("/api/metrics", headers=headers)
    assert metrics_resp.status_code == 200
    m = metrics_resp.json()
    assert "ttfa_ms" in m
    assert "underruns" in m
    assert "errors" in m


def test_cors_allowlist_and_index_served(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)

    allowed = client.options(
        "/api/health",
        headers={
            "Origin": "https://allowed.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert allowed.headers.get("access-control-allow-origin") == "https://allowed.example.com"

    disallowed = client.options(
        "/api/health",
        headers={
            "Origin": "https://evil.example.net",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert disallowed.headers.get("access-control-allow-origin") is None

    index = client.get("/")
    assert index.status_code == 200
    assert "Live Voice Translator" in index.text
    assert "toggleSpeakerBtn" in index.text
    assert "headphonesBanner" in index.text
    assert "statusAlertBanner" in index.text
    assert "dismissStatusAlertBtn" in index.text
    assert "tapToHearBtn" in index.text
    assert "copyInviteBtn" in index.text
    assert "passthroughSwitchBtn" in index.text
    assert "mixSegmented" in index.text
    assert "latencySegmented" in index.text
    assert "guestJoinCard" in index.text


def test_presets_and_host_guest_role_controls(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    headers = {"X-Access-Code": TEST_ACCESS_CODE}

    presets = client.get("/api/presets")
    assert presets.status_code == 200
    p_body = presets.json()
    assert p_body["mix_presets"] == [0, 1, 5, 10, 12]
    assert [p["ms"] for p in p_body["latency_presets"]] == [150, 250, 400, 650]

    # Host mints token -> receives host_token
    host_resp = client.post(
        "/api/token",
        json={
            "room_id": "hunt-room",
            "display_name": "Mateen",
            "peer_id": "host-1",
            "role": "host",
            "hear_language": "ur",
            "profile_id": "default_client_call",
        },
        headers=headers,
    )
    assert host_resp.status_code == 200
    host_data = host_resp.json()
    host_token = host_data.get("host_token")
    assert host_token, "Host MUST receive host_token"

    # Guest mints token -> NEVER receives host_token
    guest_resp = client.post(
        "/api/token",
        json={
            "room_id": "hunt-room",
            "display_name": "USA Client",
            "peer_id": "guest-1",
            "role": "guest",
            "hear_language": "en",
            "profile_id": "default_client_call",
        },
        headers=headers,
    )
    assert guest_resp.status_code == 200
    assert "host_token" not in guest_resp.json()

    # Room state NEVER leaks host_token
    st = client.get("/api/room/hunt-room/state", headers=headers)
    assert st.status_code == 200
    assert host_token not in st.text

    # Unprivileged Guest attempt on /host-controls -> 403 Forbidden
    guest_try = client.post(
        "/api/room/hunt-room/host-controls",
        json={"guest_hear_language": "ja", "vad_silence_duration_ms": 150},
        headers=headers,
    )
    assert guest_try.status_code == 403

    # Authorized Host updates guest language, mix %, and latency preset -> 200 OK
    host_try = client.post(
        "/api/room/hunt-room/host-controls",
        json={
            "host_hear_language": "ur",
            "guest_hear_language": "en",
            "ducking_enabled": True,
            "ducking_gain": 0.05,
            "vad_silence_duration_ms": 150,
        },
        headers={**headers, "X-Host-Token": host_token},
    )
    assert host_try.status_code == 200
    updated = host_try.json()
    assert updated["default_guest_hear_language"] == "en"
    assert updated["vad_silence_duration_ms"] == 150
    assert updated["ducking_enabled"] is True
    assert updated["ducking_gain"] == 0.05
    assert host_token not in host_try.text


def test_livekit_bridge_exposes_send_status_and_broadcast_status() -> None:
    from backend.livekit_bridge import LiveKitBridge, _RoomTransportAdapter

    assert hasattr(_RoomTransportAdapter, "send_status")
    assert hasattr(_RoomTransportAdapter, "clear_outbound_audio")
    assert hasattr(LiveKitBridge, "broadcast_status")
