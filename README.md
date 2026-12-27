# Real-Time Voice Translator (Urdu ↔ English / Japanese / Chinese)

A lightweight, real-time bilingual **video-call voice translator** built for USA / international client calls on modest Windows hardware.

- **You speak natural Urdu** → Client hears professional **American English** (or `ja` / `zh` / etc.).
- **Client speaks English** → You hear clear **Urdu** (preserving technical terms like `API`, `invoice`, `milestone`, `deadline`, `sprint`, `deployment`).
- **Direct video, isolated translated audio:** LiveKit SFU forwards camera video directly between peers while the Python bot subscribes to human microphones only and publishes isolated per-peer tracks (`to:<peer_id>`). Both the bot and browser run with `autoSubscribe: false` so you **never** hear double-audio.
- **Free Tier safe defaults:** Starts in `DUPLEX_MODE=half_duplex` and `SWAP_MODE=hard_swap` to avoid Free Tier `429` concurrency limits. Switch to `full_duplex` + `blue_green` after upgrading to Paid Tier 1+.

> **Privacy Warning (Free Tier):** Free Tier Gemini API audio/transcripts may be reviewed by Google to improve products. **Do not** run confidential USA client calls until you upgrade to a Paid Tier API key.

---

## Quick Start (Windows PowerShell 5.1)

### 1. Install dependencies (pins Python 3.12 via `uv`)

```powershell
Set-Location "d:\voice translater"
uv python install 3.12
uv sync --group dev
```

### 2. Configure `.env`

```powershell
Copy-Item .env.example .env
```

Edit `.env` and fill in:
- `GEMINI_API_KEY`: Your Google AI Studio key (keep secret — never sent to browsers).
- `APP_ACCESS_CODE`: Choose a passcode to protect `/api/token`, profile edits, and mid-call config updates.
- `DUPLEX_MODE`: `half_duplex` (Free Tier) or `full_duplex` (Paid Tier 1+).
- `SWAP_MODE`: `hard_swap` (Free Tier) or `blue_green` (Paid Tier 1+).
- `LIVEKIT_URL` / `LIVEKIT_API_KEY` / `LIVEKIT_API_SECRET`: Local LiveKit or LiveKit Cloud credentials.

### 3. Phase 0 Live Verification Gate (`smoke_gemini_live.py`)

Before running real calls, test config compatibility offline first:

```powershell
uv run python scripts/smoke_gemini_live.py --dry-run
uv run python scripts/benchmark_loopback.py --mock
```

Once `GEMINI_API_KEY` is in `.env`, run the live Gemini probe:

```powershell
uv run python scripts/smoke_gemini_live.py --test-echo-target --test-concurrency
```

This checks model acceptance (`gemini-4-live-translate`), `response_modalities=["AUDIO"]`, `echo_target_language` (`False` vs `True`), and whether your key allows 1 or 2 concurrent streams.

---

## Running LiveKit (Choose One)

### Option A — Recommended for Phone (4G) & USA Client Calls: **LiveKit Cloud Free Tier**

No TLS proxy, no router port forwarding, no firewall rules, and full TURN relay support across 4G/corporate NATs.

1. Create a free project at LiveKit Cloud.
2. Put your project credentials in `.env`:
   ```env
   LIVEKIT_URL=wss://your-project.livekit.cloud
   LIVEKIT_API_KEY=API...
   LIVEKIT_API_SECRET=...
   ```
3. Start the FastAPI server + bot:
   ```powershell
   uv run uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```

### Option B — Local Wi-Fi Testing: `livekit-server.exe` + `mkcert` + `Caddy`

> **Important Tunnel Warning:** Free **`cloudflared`** and **`ngrok`** tunnels only proxy HTTP/HTTPS (FastAPI). They do **NOT** tunnel WebRTC UDP media ports (`50000-50200`). For 4G or external internet calls, use **LiveKit Cloud Free Tier** (Option A).

#### 1. Download official Windows `livekit-server.exe`

```powershell
powershell -ExecutionPolicy Bypass -File scripts\download_livekit.ps1
```

#### 2. Configure `livekit.yaml` (and Hyper-V / WSL2 `--node-ip` trap)

```powershell
Copy-Item livekit.yaml.example livekit.yaml
```

Find your **Wi-Fi IPv4 address** via `ipconfig` (e.g. `192.168.1.50`). If your PC has Hyper-V, WSL2, or Docker virtual adapters, LiveKit may advertise the wrong IP unless you set `rtc.node_ip` in `livekit.yaml` or pass `--node-ip`:

```powershell
.\bin\livekit-server.exe --config livekit.yaml --node-ip 192.168.1.50
```

*(For quick single-laptop localhost-only testing without LAN access, `.\bin\livekit-server.exe --dev` is sufficient.)*

#### 3. Windows Firewall Rules (Private Profile Only)

Run in an **Administrator** PowerShell (note: `--dev` / LAN testing does **not** use `3478`/`5349`):

```powershell
New-NetFirewallRule -DisplayName "LiveKit Signaling TCP" -Direction Inbound -Protocol TCP -LocalPort 7880,7881 -Action Allow -Profile Private
New-NetFirewallRule -DisplayName "LiveKit WebRTC Media UDP" -Direction Inbound -Protocol UDP -LocalPort 50000-50200 -Action Allow -Profile Private
```

#### 4. HTTPS + WSS on Local Wi-Fi (`mkcert` + `Caddy`)

Modern browsers block `getUserMedia()` (mic/camera) on plain `http://<LAN-IP>`, and block `ws://` from an `https://` page (**Mixed Content**). `livekit-server.exe` has no top-level TLS option for WS signaling, so proxy both FastAPI and LiveKit through Caddy:

1. Generate a local LAN cert with `mkcert`:
   ```powershell
   mkcert -install
   New-Item -ItemType Directory -Force certs | Out-Null
   mkcert -cert-file certs\dev.pem -key-file certs\dev-key.pem 192.168.1.50 localhost 127.0.0.1
   ```
2. **Trust `rootCA.pem` on your phone:** Run `mkcert -CAROOT` to locate `rootCA.pem`, transfer it to your phone, and install/trust it:
   - **Android:** Settings → Security → Encryption & credentials → Install a certificate → CA certificate.
   - **iOS:** Open `rootCA.pem` → Install Profile → Settings → General → About → Certificate Trust Settings → enable full trust.
3. Copy `Caddyfile.example` to `Caddyfile`, replace `192.168.1.50` with your Wi-Fi IP, and start Caddy:
   ```powershell
   Copy-Item Caddyfile.example Caddyfile
   caddy run --config Caddyfile
   ```
4. Set in `.env`:
   ```env
   LIVEKIT_URL=ws://127.0.0.1:7880
   LIVEKIT_PUBLIC_URL=wss://192.168.1.50:7443
   CORS_ORIGINS=https://192.168.1.50:8443,http://localhost:8000,http://127.0.0.1:8000
   ```
5. Start FastAPI and open `https://192.168.1.50:8443` on both your laptop and phone:
   ```powershell
   uv run uvicorn backend.main:app --host 127.0.0.1 --port 8000
   ```

---

## Frontend Vendor Bundle (Offline Ready)

The UI loads `livekit-client` from the local vendored bundle at `frontend/vendor/livekit-client.umd.min.js` (zero build step, works offline on LAN Wi-Fi). If you ever want to update it, fetch the latest UMD release from jsDelivr (`livekit-client@<ver>/dist/livekit-client.umd.min.js`) into `frontend/vendor/livekit-client.umd.min.js`.

---

## Client Profiles (Glossary & Tone)

Profiles live as JSON files in `profiles/` (e.g. `profiles/default_client_call.json`, `profiles/tech_meeting.json`) and can also be managed via REST API:

- `GET /api/profiles` / `GET /api/profiles/{id}`
- `POST /api/profiles` (requires `X-Access-Code` when `APP_ACCESS_CODE` is set)
- `PUT /api/profiles/{id}` (requires `X-Access-Code`)
- `DELETE /api/profiles/{id}` (requires `X-Access-Code`)

Because Gemini Live reads `system_instruction` at session setup only, changing the **profile**, **hear language**, or **voice** mid-call triggers a session swap (`hard_swap` on Free Tier, `blue_green` on Paid Tier).

---

## Running Tests & Syntax Checks

```powershell
uv run pytest -q
node --check frontend/app.js
```

## Key API Endpoints

| Method | Path | Auth | Purpose |
|---|---|---|---|
| `GET` | `/api/health` | Public | Status, duplex/swap mode, key configured bool, active rooms |
| `GET` | `/api/languages` | Public | Supported languages (`ur`, `en`, `ja`, `zh`, etc.) |
| `GET` | `/api/voices` | Public | Available voice presets (`auto` = instant voice replication) |
| `GET/POST/PUT/DELETE` | `/api/profiles` | Mutations protected | Client glossary & tone JSON profiles |
| `POST` | `/api/token` | Protected + rate limited | Mint LiveKit JWT, register peer, ensure bot joined |
| `GET` | `/api/room/{room_id}/state` | Protected | Current room peers & translation state |
| `POST` | `/api/room/{room_id}/config` | Protected | Mid-call language, voice, profile, ducking update |
| `GET` | `/api/metrics` | Protected | TTFA, RTF, queue depth, underruns, swap/error counts |
