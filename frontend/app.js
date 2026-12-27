/* Real-Time Voice Translator — Video Call Client (WhatsApp-grade UX)
 *
 * CRITICAL ISOLATION & RELIABILITY:
 * - Connects to LiveKit with { autoSubscribe: false }.
 * - Subscribes ONLY to remote human video tracks (NEVER raw mic audio).
 * - Subscribes ONLY to the bot's translated audio track named `to:<my_identity>`.
 * - Verifies `participant.identity === state.botIdentity` on all DataReceived packets.
 * - Single-layer VP8 (with H.264 fallback) + Opus speech preset (24kbps, DTX+RED).
 */

(() => {
  "use strict";

  const RTL_RE = /[\u0591-\u07FF\uFB1D-\uFDFD\uFE70-\uFEFC]/;
  const DEFAULT_DUCKING_GAIN = 0.12;
  const PEER_ID_STORAGE_KEY = "vt_peer_id";
  const RECONNECT_DELAYS_MS = [0, 300, 800, 1500, 3000, 5000, 8000, 10000, 10000, 10000];

  const state = {
    room: null,
    connected: false,
    joining: false,
    roomId: "",
    peerId: "",
    displayName: "",
    botIdentity: "translator-bot",
    expectedAudioTrack: "",
    micEnabled: false,
    camEnabled: false,
    speakerMuted: false,
    passthroughNoticeShown: false,
    configSeq: 0,
    dismissedAlertKey: "",
    activeAlertKey: "",
    metricsTimer: null,
    statusAlertTimer: null,
    analyserCleanup: null,
    encoder: new TextEncoder(),
    decoder: new TextDecoder(),
    attachedAudioEls: new Map(),
    remotePeerIds: new Set(),
  };

  const el = {
    statusDot: document.getElementById("statusDot"),
    connBadge: document.getElementById("connBadge"),
    qualityBadge: document.getElementById("qualityBadge"),
    signalBars: document.getElementById("signalBars"),
    qualityText: document.getElementById("qualityText"),
    modeBadge: document.getElementById("modeBadge"),
    ttfaBadge: document.getElementById("ttfaBadge"),
    copyInviteBtn: document.getElementById("copyInviteBtn"),
    openSettingsBtn: document.getElementById("openSettingsBtn"),
    closeSettingsBtn: document.getElementById("closeSettingsBtn"),
    controlsPanel: document.getElementById("controlsPanel"),
    mediaWarningBanner: document.getElementById("mediaWarningBanner"),
    mediaWarningText: document.getElementById("mediaWarningText"),
    statusAlertBanner: document.getElementById("statusAlertBanner"),
    statusAlertText: document.getElementById("statusAlertText"),
    dismissStatusAlertBtn: document.getElementById("dismissStatusAlertBtn"),
    noticeBanner: document.getElementById("noticeBanner"),
    noticeText: document.getElementById("noticeText"),
    passthroughSwitchBtn: document.getElementById("passthroughSwitchBtn"),
    dismissNoticeBtn: document.getElementById("dismissNoticeBtn"),
    remoteTile: document.getElementById("remoteTile"),
    localTile: document.getElementById("localTile"),
    remoteVideo: document.getElementById("remoteVideo"),
    localVideo: document.getElementById("localVideo"),
    remotePlaceholder: document.getElementById("remotePlaceholder"),
    localPlaceholder: document.getElementById("localPlaceholder"),
    remoteLabel: document.getElementById("remoteLabel"),
    localLabel: document.getElementById("localLabel"),
    micMeterFill: document.getElementById("micMeterFill"),
    tapToHearBtn: document.getElementById("tapToHearBtn"),
    toggleMicBtn: document.getElementById("toggleMicBtn"),
    toggleCamBtn: document.getElementById("toggleCamBtn"),
    toggleSpeakerBtn: document.getElementById("toggleSpeakerBtn"),
    joinBtn: document.getElementById("joinBtn"),
    leaveBtn: document.getElementById("leaveBtn"),
    roomIdInput: document.getElementById("roomIdInput"),
    displayNameInput: document.getElementById("displayNameInput"),
    accessCodeInput: document.getElementById("accessCodeInput"),
    hearLangSelect: document.getElementById("hearLangSelect"),
    voiceSelect: document.getElementById("voiceSelect"),
    profileSelect: document.getElementById("profileSelect"),
    duckingToggle: document.getElementById("duckingToggle"),
    expectedTrackCode: document.getElementById("expectedTrackCode"),
    sourceCaption: document.getElementById("sourceCaption"),
    translatedCaption: document.getElementById("translatedCaption"),
    roomStateSummary: document.getElementById("roomStateSummary"),
    micSilenceHint: document.getElementById("micSilenceHint"),
    audioSink: document.getElementById("audioSink"),
  };

  function getLiveKit() {
    const lk = window.LivekitClient;
    if (!lk) {
      throw new Error(
        "livekit-client bundle not loaded. Check frontend/vendor/livekit-client.umd.min.js."
      );
    }
    return lk;
  }

  function getOrCreateTabPeerId(displayName) {
    try {
      const existing = sessionStorage.getItem(PEER_ID_STORAGE_KEY);
      if (existing && /^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,63}$/.test(existing)) {
        return existing;
      }
    } catch {
      // sessionStorage may be blocked
    }
    const slug = (displayName || "peer")
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 24) || "peer";
    const rand =
      window.crypto && crypto.getRandomValues
        ? Array.from(crypto.getRandomValues(new Uint8Array(4)))
            .map((b) => b.toString(16).padStart(2, "0"))
            .join("")
        : Math.floor(Math.random() * 0xffffffff).toString(16).padStart(8, "0");
    const peerId = `${slug}-${rand}`;
    try {
      sessionStorage.setItem(PEER_ID_STORAGE_KEY, peerId);
    } catch {
      // Ignore
    }
    return peerId;
  }

  function setStatus(kind, label) {
    el.statusDot.className = "status-dot";
    if (kind === "connected" || kind === "connecting" || kind === "error") {
      el.statusDot.classList.add(kind);
    }
    el.connBadge.textContent = label;
  }

  function updateQualityBadge(quality) {
    const map = {
      excellent: { level: 4, text: "Excellent" },
      good: { level: 3, text: "Good" },
      poor: { level: 1, text: "Poor" },
      lost: { level: 0, text: "Lost" },
      unknown: { level: 0, text: "—" },
    };
    const key = String(quality || "unknown").toLowerCase();
    const info = map[key] || map.unknown;
    el.signalBars.dataset.level = String(info.level);
    el.qualityText.textContent = info.text;
  }

  function showNotice(msg, isWarning = false, options = {}) {
    if (!msg) {
      el.noticeBanner.classList.add("hidden");
      el.passthroughSwitchBtn.classList.add("hidden");
      el.dismissNoticeBtn.classList.add("hidden");
      return;
    }
    el.noticeBanner.className = isWarning
      ? "banner banner-row banner-warn"
      : "banner banner-row banner-info";
    el.noticeText.textContent = msg;
    el.dismissNoticeBtn.classList.toggle("hidden", !options.dismissible);
    if (options.switchLang) {
      el.passthroughSwitchBtn.textContent =
        options.switchLang === "ur" ? "Switch to Urdu" : "Switch to English";
      el.passthroughSwitchBtn.dataset.targetLang = options.switchLang;
      el.passthroughSwitchBtn.classList.remove("hidden");
    } else {
      el.passthroughSwitchBtn.classList.add("hidden");
    }
    el.noticeBanner.classList.remove("hidden");
  }

  function hideStatusAlert(markDismissed = false) {
    if (markDismissed && state.activeAlertKey) {
      state.dismissedAlertKey = state.activeAlertKey;
    }
    if (state.statusAlertTimer) {
      clearTimeout(state.statusAlertTimer);
      state.statusAlertTimer = null;
    }
    el.statusAlertBanner.classList.add("hidden");
  }

  function renderStatusAlert(alert) {
    if (!alert) {
      state.activeAlertKey = "";
      state.dismissedAlertKey = "";
      hideStatusAlert(false);
      return;
    }
    if (typeof alert !== "object") return;

    const type = alert.type || "";
    const code = alert.code || "";
    const key = `${type}:${code}:${alert.message || ""}`;

    if (type === "gemini_recovered") {
      state.activeAlertKey = "";
      state.dismissedAlertKey = "";
      if (state.statusAlertTimer) clearTimeout(state.statusAlertTimer);
      el.statusAlertBanner.className = "banner banner-row banner-ok";
      el.statusAlertText.textContent = alert.message || "Translation reconnected!";
      el.statusAlertBanner.classList.remove("hidden");
      state.statusAlertTimer = setTimeout(() => hideStatusAlert(false), 2500);
      return;
    }

    if (key && key === state.dismissedAlertKey) {
      return;
    }

    if (type === "gemini_error" || code) {
      state.activeAlertKey = key;
      if (state.statusAlertTimer) {
        clearTimeout(state.statusAlertTimer);
        state.statusAlertTimer = null;
      }
      const rateLimited = Boolean(alert.rate_limited) || code === "rate_limit_429";
      if (rateLimited) {
        el.statusAlertBanner.className = "banner banner-row banner-error";
        el.statusAlertText.textContent =
          "Gemini API Limit Full (429) — کوٹا ختم ہو گیا ہے، کچھ دیر انتظار کریں یا Paid Tier لگائیں۔";
      } else if (code === "invalid_config_1007") {
        el.statusAlertBanner.className = "banner banner-row banner-error";
        el.statusAlertText.textContent =
          alert.message || "Gemini invalid config (1007). Check model/settings.";
      } else {
        el.statusAlertBanner.className = "banner banner-row banner-warn";
        el.statusAlertText.textContent =
          alert.message || "Gemini connection dropped — auto-reconnecting...";
      }
      el.statusAlertBanner.classList.remove("hidden");
    }
  }

  function showMediaWarning(msg) {
    if (msg) {
      el.mediaWarningText.textContent = msg;
    }
    el.mediaWarningBanner.classList.remove("hidden");
  }

  function detectDirection(text, langHint) {
    if (langHint === "ur" || langHint === "ar") {
      return "rtl";
    }
    if (text && RTL_RE.test(text)) {
      return "rtl";
    }
    return "ltr";
  }

  function updateCaption(targetEl, text, langHint) {
    if (!text) return;
    targetEl.textContent = text;
    targetEl.dir = detectDirection(text, langHint);
  }

  function buildHeaders() {
    const headers = { "Content-Type": "application/json" };
    const code = el.accessCodeInput.value.trim();
    if (code) {
      headers["X-Access-Code"] = code;
    }
    return headers;
  }

  function checkSecureContextHint() {
    const isLocal =
      location.hostname === "localhost" ||
      location.hostname === "127.0.0.1" ||
      location.hostname === "[::1]";
    if (!window.isSecureContext && !isLocal) {
      showMediaWarning(
        `Opened over plain HTTP (${location.origin}). Phones and browsers block mic/camera on non-HTTPS LAN IPs. Use Caddy + mkcert (https://) on Wi-Fi or LiveKit Cloud.`
      );
    }
  }

  function applyUrlParams() {
    const params = new URLSearchParams(window.location.search);
    const roomParam = (params.get("room") || "").trim();
    const hearParam = (params.get("hear") || "").trim().toLowerCase();
    const nameParam = (params.get("name") || "").trim();

    if (roomParam) {
      el.roomIdInput.value = roomParam;
      if (!nameParam && el.displayNameInput.value === "Host") {
        el.displayNameInput.value = "Guest";
      }
    }
    if (nameParam) {
      el.displayNameInput.value = nameParam;
    }
    if (hearParam && el.hearLangSelect.querySelector(`option[value="${hearParam}"]`)) {
      el.hearLangSelect.value = hearParam;
    }
  }

  async function loadMetadata() {
    try {
      const [healthRes, langRes, voiceRes, profileRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/languages"),
        fetch("/api/voices"),
        fetch("/api/profiles"),
      ]);

      if (healthRes.ok) {
        const health = await healthRes.json();
        el.modeBadge.textContent = `${health.duplex_mode} · ${health.swap_mode}`;
        if (!state.connected && !state.joining) {
          setStatus("idle", "Ready · Click Join");
        }
        if (!health.gemini_key_configured) {
          showNotice(
            "GEMINI_API_KEY is not configured yet in .env — UI & WebRTC room controls work, translation requires the API key.",
            true,
            { dismissible: true }
          );
        }
      }

      if (langRes.ok) {
        const data = await langRes.json();
        const langs = data.languages || {};
        el.hearLangSelect.innerHTML = "";
        for (const [code, info] of Object.entries(langs)) {
          if (code === "auto") continue;
          const opt = document.createElement("option");
          opt.value = code;
          opt.textContent = `${info.name} (${info.native})`;
          el.hearLangSelect.appendChild(opt);
        }
        if (langs.en) el.hearLangSelect.value = "en";
      }

      // Apply ?room= and ?hear= AFTER languages populate so defaults never overwrite URL params!
      applyUrlParams();

      if (voiceRes.ok) {
        const data = await voiceRes.json();
        const voices = data.voices || ["auto"];
        el.voiceSelect.innerHTML = "";
        for (const voice of voices) {
          const opt = document.createElement("option");
          opt.value = voice;
          opt.textContent =
            voice === "auto" ? "auto (Instant Voice Replication)" : voice;
          el.voiceSelect.appendChild(opt);
        }
      }

      if (profileRes.ok) {
        const data = await profileRes.json();
        const profiles = data.profiles || [];
        el.profileSelect.innerHTML = "";
        if (profiles.length === 0) {
          const opt = document.createElement("option");
          opt.value = "default_client_call";
          opt.textContent = "default_client_call";
          el.profileSelect.appendChild(opt);
        } else {
          for (const p of profiles) {
            const opt = document.createElement("option");
            opt.value = p.id;
            opt.textContent = p.name ? `${p.name} (${p.id})` : p.id;
            el.profileSelect.appendChild(opt);
          }
        }
      }
    } catch (err) {
      showNotice(`Failed to load server metadata: ${err.message}`, true, { dismissible: true });
    }
  }

  function removeAudioElementsByKey(key) {
    const existing = state.attachedAudioEls.get(key);
    if (existing) {
      existing.remove();
      state.attachedAudioEls.delete(key);
    }
    for (const node of Array.from(el.audioSink.querySelectorAll("audio"))) {
      if (node.dataset.trackSid === key) {
        node.remove();
      }
    }
  }

  function updateTapToHearOverlay() {
    if (!state.room || state.speakerMuted) {
      el.tapToHearBtn.classList.add("hidden");
      return;
    }
    el.tapToHearBtn.classList.toggle("hidden", Boolean(state.room.canPlaybackAudio));
  }

  async function safePlayAudioEl(audioEl) {
    if (!audioEl) return;
    audioEl.muted = state.speakerMuted;
    audioEl.volume = 1.0;
    if (state.speakerMuted) return;
    try {
      await audioEl.play();
    } catch (err) {
      if (err && err.name === "AbortError") return;
      el.tapToHearBtn.classList.remove("hidden");
    }
  }

  async function unlockPlaybackFromGesture() {
    if (state.room && typeof state.room.startAudio === "function") {
      try {
        await state.room.startAudio();
      } catch {
        // Ignore; retry button remains visible if still blocked
      }
    }
    for (const audioEl of state.attachedAudioEls.values()) {
      audioEl.muted = state.speakerMuted;
      if (!state.speakerMuted && audioEl.paused) {
        await safePlayAudioEl(audioEl);
      }
    }
    updateTapToHearOverlay();
  }

  function maybeSubscribePublication(lk, publication, participant) {
    if (!participant || !publication) return;
    const isBot = participant.identity === state.botIdentity;
    const pubName = publication.trackName || "";
    const kind = publication.kind;

    // 1. Remote HUMAN video only — NEVER raw human mic audio!
    if (!isBot && kind === lk.Track.Kind.Video) {
      publication.setSubscribed(true);
      return;
    }

    // 2. Bot's translated audio ONLY if addressed exclusively to `to:<my_identity>`
    if (
      isBot &&
      kind === lk.Track.Kind.Audio &&
      pubName === state.expectedAudioTrack
    ) {
      publication.setSubscribed(true);
      return;
    }

    if (publication.isSubscribed) {
      publication.setSubscribed(false);
    }
  }

  function attachTrack(lk, track, publication, participant) {
    const isBot = participant && participant.identity === state.botIdentity;
    if (track.kind === lk.Track.Kind.Video && !isBot) {
      track.attach(el.remoteVideo);
      el.remoteVideo.muted = true;
      el.remoteVideo.play().catch(() => {});
      el.remotePlaceholder.classList.add("hidden");
      el.remoteLabel.textContent = participant.name || participant.identity;
      return;
    }

    if (
      track.kind === lk.Track.Kind.Audio &&
      isBot &&
      publication &&
      publication.trackName === state.expectedAudioTrack
    ) {
      const key = publication.trackSid || track.sid || state.expectedAudioTrack;
      const existing = state.attachedAudioEls.get(key);
      if (existing) {
        existing.muted = state.speakerMuted;
        if (existing.paused && !state.speakerMuted) {
          safePlayAudioEl(existing);
        }
        return;
      }

      removeAudioElementsByKey(key);

      const audioEl = track.attach();
      audioEl.autoplay = true;
      audioEl.setAttribute("playsinline", "");
      audioEl.volume = 1.0;
      audioEl.muted = state.speakerMuted;
      audioEl.dataset.trackSid = key;
      el.audioSink.appendChild(audioEl);
      state.attachedAudioEls.set(key, audioEl);
      safePlayAudioEl(audioEl);
    }
  }

  function detachTrack(lk, track, publication) {
    if (track.kind === lk.Track.Kind.Video) {
      track.detach(el.remoteVideo);
      const src = el.remoteVideo.srcObject;
      const stillHasLiveVideo =
        src &&
        typeof src.getVideoTracks === "function" &&
        src.getVideoTracks().some((t) => t.readyState === "live");
      if (!stillHasLiveVideo) {
        el.remotePlaceholder.classList.remove("hidden");
      }
      return;
    }
    if (track.kind === lk.Track.Kind.Audio) {
      track.detach();
      const key = (publication && publication.trackSid) || track.sid || state.expectedAudioTrack;
      removeAudioElementsByKey(key);
    }
  }

  function scanExistingParticipants(lk, room) {
    if (!room || !room.remoteParticipants) return;
    for (const participant of room.remoteParticipants.values()) {
      for (const pub of participant.trackPublications.values()) {
        maybeSubscribePublication(lk, pub, participant);
        if (pub.isSubscribed && pub.track) {
          attachTrack(lk, pub.track, pub, participant);
        }
      }
    }
  }

  function renderRoomState(data) {
    if (!data || typeof data !== "object") return;
    const peers = data.peers || {};
    const count = Object.keys(peers).length;
    const passthrough = data.passthrough ? " · passthrough" : "";
    const duplex = data.duplex_mode || "";
    el.roomStateSummary.textContent = `Room: ${data.room_id || state.roomId} · ${count} peer(s)${passthrough}`;
    if (duplex) {
      el.modeBadge.textContent = `${duplex} · ${data.swap_mode || ""}`.trim();
    }
    const placeholderText = el.remotePlaceholder.querySelector("p");
    if (placeholderText && state.connected) {
      placeholderText.textContent =
        count <= 1
          ? "Waiting for other person to join..."
          : "Waiting for remote participant video…";
    }
    if ("status_alert" in data) {
      renderStatusAlert(data.status_alert);
    }
    if (data.passthrough) {
      const firstPeer = Object.values(peers)[0];
      const currentLang =
        firstPeer && firstPeer.hear_language
          ? String(firstPeer.hear_language).toLowerCase()
          : "en";
      const switchTo = currentLang === "ur" ? "en" : "ur";
      showNotice(
        `Passthrough ON — both devices selected the same language (${currentLang.toUpperCase()}). Switch one device to translate live.`,
        true,
        { switchLang: switchTo }
      );
      state.passthroughNoticeShown = true;
    } else if (state.passthroughNoticeShown) {
      showNotice("");
      state.passthroughNoticeShown = false;
    }
  }

  async function pollMetrics() {
    try {
      const res = await fetch("/api/metrics", { headers: buildHeaders() });
      if (!res.ok) return;
      const m = await res.json();
      const ttfa =
        m.ttfa_ms && m.ttfa_ms.latest != null
          ? `${Math.round(m.ttfa_ms.latest)} ms`
          : "—";
      el.ttfaBadge.textContent = `TTFA: ${ttfa}`;
    } catch {
      // Ignore transient poll errors
    }
  }

  function startMicAnalyser(lk, audioTrack) {
    stopMicAnalyser();
    if (!audioTrack || typeof lk.createAudioAnalyser !== "function") return;
    try {
      const analyser = lk.createAudioAnalyser(audioTrack, {
        fftSize: 256,
        smoothingTimeConstant: 0.5,
      });
      let rafId = 0;
      let active = true;
      const tick = () => {
        if (!active) return;
        const vol = analyser.calculateVolume();
        const pct = Math.min(100, Math.round(vol * 140));
        el.micMeterFill.style.width = `${pct}%`;
        rafId = requestAnimationFrame(tick);
      };
      rafId = requestAnimationFrame(tick);
      state.analyserCleanup = () => {
        active = false;
        if (rafId) cancelAnimationFrame(rafId);
        try {
          analyser.cleanup();
        } catch {
          // Ignore
        }
        el.micMeterFill.style.width = "0%";
      };
    } catch {
      // Analyser is optional UX polish
    }
  }

  function stopMicAnalyser() {
    if (state.analyserCleanup) {
      state.analyserCleanup();
      state.analyserCleanup = null;
    }
  }

  async function publishVideoWithFallback(room, lk) {
    const codecs = ["vp8", "h264"];
    let lastErr = null;
    for (const codec of codecs) {
      let videoTrack = null;
      try {
        try {
          videoTrack = await lk.createLocalVideoTrack({
            facingMode: "user",
            resolution: lk.VideoPresets.h360.resolution,
          });
        } catch {
          videoTrack = await lk.createLocalVideoTrack();
        }
        await room.localParticipant.publishTrack(videoTrack, {
          simulcast: false,
          videoCodec: codec,
          videoEncoding: {
            maxBitrate: 450000,
            maxFramerate: 20,
          },
          degradationPreference: "maintain-framerate",
        });
        videoTrack.attach(el.localVideo);
        el.localVideo.muted = true;
        el.localVideo.play().catch(() => {});
        el.localPlaceholder.classList.add("hidden");
        return true;
      } catch (err) {
        lastErr = err;
        if (videoTrack) {
          try {
            videoTrack.stop();
          } catch {
            // Ignore
          }
        }
      }
    }
    throw lastErr || new Error("Failed to publish camera track.");
  }

  async function joinCall() {
    const roomId = el.roomIdInput.value.trim();
    const displayName = el.displayNameInput.value.trim() || "Guest";
    if (!roomId) {
      showNotice("Please enter a Room ID.", true, { dismissible: true });
      return;
    }
    if (state.joining) return;

    state.joining = true;
    el.joinBtn.disabled = true;
    setStatus("connecting", "Connecting…");
    showNotice("");

    try {
      const lk = getLiveKit();
      const tabPeerId = getOrCreateTabPeerId(displayName);
      const tokenRes = await fetch("/api/token", {
        method: "POST",
        headers: buildHeaders(),
        body: JSON.stringify({
          room_id: roomId,
          display_name: displayName,
          peer_id: tabPeerId,
          hear_language: el.hearLangSelect.value,
          voice: el.voiceSelect.value,
          profile_id: el.profileSelect.value,
          ducking_enabled: el.duckingToggle.checked,
          ducking_gain: DEFAULT_DUCKING_GAIN,
          access_code: el.accessCodeInput.value.trim() || undefined,
        }),
      });

      if (!tokenRes.ok) {
        const errBody = await tokenRes.json().catch(() => ({}));
        throw new Error(errBody.detail || `Token request failed (${tokenRes.status})`);
      }

      const info = await tokenRes.json();
      state.roomId = info.room_id;
      state.peerId = info.peer_id;
      state.displayName = displayName;
      state.botIdentity = info.bot_identity || "translator-bot";
      state.expectedAudioTrack = info.expected_audio_track || `to:${info.peer_id}`;
      el.expectedTrackCode.textContent = state.expectedAudioTrack;
      updateLocalLabel();

      if (info.bot_status && info.bot_status.status === "offline") {
        showNotice(
          info.bot_status.detail || "Translator bot is offline; start livekit-server.",
          true,
          { dismissible: true }
        );
      }

      const reconnectPolicy = {
        nextRetryDelayInMs: (ctx) => {
          if (ctx.retryCount >= RECONNECT_DELAYS_MS.length) {
            return null;
          }
          const base = RECONNECT_DELAYS_MS[ctx.retryCount];
          const jitter = Math.floor(Math.random() * 250);
          return base + jitter;
        },
      };

      // CRITICAL: autoSubscribe MUST be false to prevent double-audio!
      const room = new lk.Room({
        adaptiveStream: true,
        dynacast: true,
        stopMicTrackOnMute: false,
        reconnectPolicy,
        audioCaptureDefaults: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          voiceIsolation: true,
        },
        publishDefaults: {
          audioPreset: lk.AudioPresets.speech,
          dtx: true,
          red: true,
          simulcast: false,
          videoSimulcastLayers: [],
          videoCodec: "vp8",
          videoEncoding: {
            maxBitrate: 450000,
            maxFramerate: 20,
          },
          degradationPreference: "maintain-framerate",
        },
      });
      state.room = room;

      room.on(lk.RoomEvent.TrackPublished, (publication, participant) => {
        maybeSubscribePublication(lk, publication, participant);
      });

      room.on(lk.RoomEvent.TrackSubscriptionPermissionChanged, (publication, _status, participant) => {
        maybeSubscribePublication(lk, publication, participant);
      });

      room.on(lk.RoomEvent.TrackSubscriptionFailed, (trackSid, participant) => {
        if (participant) {
          for (const pub of participant.trackPublications.values()) {
            if (pub.trackSid === trackSid) {
              setTimeout(() => maybeSubscribePublication(lk, pub, participant), 400);
            }
          }
        }
        showNotice("Track subscription briefly failed — retrying…", true, { dismissible: true });
      });

      room.on(lk.RoomEvent.TrackSubscribed, (track, publication, participant) => {
        attachTrack(lk, track, publication, participant);
      });

      room.on(lk.RoomEvent.TrackUnsubscribed, (track, publication) => {
        detachTrack(lk, track, publication);
      });

      room.on(lk.RoomEvent.TrackUnpublished, (publication) => {
        if (publication && publication.track) {
          detachTrack(lk, publication.track, publication);
        }
      });

      room.on(lk.RoomEvent.ParticipantConnected, (participant) => {
        if (participant.identity !== state.botIdentity) {
          state.remotePeerIds.add(participant.identity);
        }
      });

      room.on(lk.RoomEvent.ParticipantDisconnected, (participant) => {
        if (participant.identity === state.botIdentity) {
          showNotice(
            "Translator bot disconnected — leave and rejoin to restart translation.",
            true,
            { dismissible: true }
          );
          return;
        }
        state.remotePeerIds.delete(participant.identity);
        if (state.remotePeerIds.size === 0) {
          el.remotePlaceholder.classList.remove("hidden");
          const p = el.remotePlaceholder.querySelector("p");
          if (p) p.textContent = "Waiting for other person to join...";
          el.remoteLabel.textContent = "Remote Participant";
        }
      });

      room.on(lk.RoomEvent.ConnectionQualityChanged, (quality, participant) => {
        if (participant && participant.isLocal) {
          updateQualityBadge(quality);
        }
      });

      room.on(lk.RoomEvent.ActiveSpeakersChanged, (speakers) => {
        const localSpeaking = speakers.some((s) => s.isLocal);
        const remoteSpeaking = speakers.some(
          (s) => !s.isLocal && s.identity !== state.botIdentity
        );
        el.localTile.classList.toggle("speaking", localSpeaking);
        el.remoteTile.classList.toggle("speaking", remoteSpeaking);
        if (localSpeaking) {
          el.micSilenceHint.textContent = "";
        }
      });

      room.on(lk.RoomEvent.LocalAudioSilenceDetected, () => {
        if (state.micEnabled) {
          el.micSilenceHint.textContent = "No mic audio detected — check input device.";
        }
      });

      room.on(lk.RoomEvent.Reconnecting, () => {
        setStatus("connecting", "Reconnecting…");
      });

      room.on(lk.RoomEvent.Reconnected, () => {
        setStatus("connected", `Connected · ${state.roomId}`);
        scanExistingParticipants(lk, room);
      });

      room.on(lk.RoomEvent.DataReceived, (payload, participant, _kind, topic) => {
        // CRITICAL: Only trust bot-originated control, caption, and status packets!
        if (!participant || participant.identity !== state.botIdentity) {
          return;
        }
        try {
          const text = state.decoder.decode(payload);
          const msg = JSON.parse(text);
          if (topic === "lk.translation") {
            if (msg.target_peer_id && state.peerId && msg.target_peer_id !== state.peerId) {
              return;
            }
            const srcText = msg.input_text || msg.input_transcript || "";
            const outText = msg.output_text || msg.output_transcript || "";
            if (srcText) {
              updateCaption(el.sourceCaption, srcText, msg.source_lang);
            }
            if (outText) {
              updateCaption(el.translatedCaption, outText, msg.target_lang);
            }
          } else if (topic === "lk.control") {
            renderRoomState(msg);
          } else if (topic === "lk.status") {
            renderStatusAlert(msg);
          }
        } catch {
          // Ignore malformed data packets
        }
      });

      room.on(lk.RoomEvent.Connected, () => {
        scanExistingParticipants(lk, room);
      });

      room.on(lk.RoomEvent.AudioPlaybackStatusChanged, () => {
        updateTapToHearOverlay();
      });

      room.on(lk.RoomEvent.TrackMuted, (pub, participant) => {
        if (!participant || !participant.isLocal) return;
        if (pub.kind === lk.Track.Kind.Audio) state.micEnabled = false;
        if (pub.kind === lk.Track.Kind.Video) {
          state.camEnabled = false;
          el.localPlaceholder.classList.remove("hidden");
        }
        updateMediaButtons();
      });

      room.on(lk.RoomEvent.TrackUnmuted, (pub, participant) => {
        if (!participant || !participant.isLocal) return;
        if (pub.kind === lk.Track.Kind.Audio) state.micEnabled = true;
        if (pub.kind === lk.Track.Kind.Video) {
          state.camEnabled = true;
          el.localPlaceholder.classList.add("hidden");
        }
        updateMediaButtons();
      });

      room.on(lk.RoomEvent.Disconnected, () => {
        cleanupLocalState(false);
      });

      await room.connect(info.livekit_url, info.token, {
        autoSubscribe: false,
      });
      state.connected = true;
      setStatus("connected", `Connected · ${roomId}`);

      // Expose Leave & controls immediately (never block Leave during media capture!)
      el.joinBtn.classList.add("hidden");
      el.leaveBtn.classList.remove("hidden");
      el.toggleMicBtn.disabled = false;
      el.toggleCamBtn.disabled = false;
      el.roomIdInput.disabled = true;
      el.displayNameInput.disabled = true;
      updateLocalLabel();

      // Attempt audio unlock right away; show centered button if browser blocks it.
      await unlockPlaybackFromGesture();
      scanExistingParticipants(lk, room);

      if (state.metricsTimer) clearInterval(state.metricsTimer);
      state.metricsTimer = setInterval(pollMetrics, 2500);
      pollMetrics();

      // Acquire mic & camera asynchronously without blocking Leave button.
      enableLocalMedia(room, lk);
    } catch (err) {
      setStatus("error", "Connection failed");
      showNotice(err.message || String(err), true, { dismissible: true });
      if (state.room) {
        const oldRoom = state.room;
        state.room = null;
        try {
          await oldRoom.disconnect();
        } catch {
          // Ignore
        }
      }
      cleanupLocalState(true);
    } finally {
      state.joining = false;
      el.joinBtn.disabled = false;
    }
  }

  async function enableLocalMedia(room, lk) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      state.micEnabled = false;
      state.camEnabled = false;
      updateMediaButtons();
      showMediaWarning(
        "navigator.mediaDevices.getUserMedia() is unavailable. Serve over HTTPS (Caddy + mkcert) or localhost, or use LiveKit Cloud."
      );
      return;
    }

    const errors = [];
    let micPublished = false;
    let camPublished = false;

    // 1. MICROPHONE independently with Opus speech preset (24kbps, DTX+RED)
    let audioTrack = null;
    try {
      try {
        audioTrack = await lk.createLocalAudioTrack({
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          voiceIsolation: true,
        });
      } catch {
        audioTrack = await lk.createLocalAudioTrack();
      }
      if (!state.connected || state.room !== room) {
        audioTrack.stop();
        return;
      }
      await room.localParticipant.publishTrack(audioTrack, {
        audioPreset: lk.AudioPresets.speech,
        dtx: true,
        red: true,
      });
      micPublished = true;
      startMicAnalyser(lk, audioTrack);
    } catch (err) {
      if (audioTrack) {
        try {
          audioTrack.stop();
        } catch {
          // Ignore
        }
      }
      const hint =
        err.name === "NotAllowedError" || err.name === "SecurityError"
          ? "Allow microphone permission and use https://."
          : "Check that a microphone is connected and not used by another app.";
      errors.push(`Microphone failed (${err.name}: ${err.message}). ${hint}`);
    }

    // 2. CAMERA independently (single-layer VP8 -> H.264 fallback)
    if (state.connected && state.room === room) {
      try {
        await publishVideoWithFallback(room, lk);
        camPublished = true;
      } catch (err) {
        el.localPlaceholder.classList.remove("hidden");
        const hint =
          err.name === "NotAllowedError" || err.name === "SecurityError"
            ? "Allow camera permission and ensure https://."
            : "Check that a camera is present and not busy in another app.";
        errors.push(`Camera failed (${err.name}: ${err.message}). ${hint}`);
      }
    }

    state.micEnabled = micPublished;
    state.camEnabled = camPublished;
    updateMediaButtons();

    if (errors.length > 0) {
      showMediaWarning(errors.join(" | "));
    } else {
      el.mediaWarningBanner.classList.add("hidden");
    }
  }

  function updateLocalLabel() {
    const name = state.displayName || el.displayNameInput.value.trim() || "You";
    if (!state.connected) {
      el.localLabel.textContent = `${name} · Preview`;
      return;
    }
    const micText = state.micEnabled ? "Mic On" : "Mic Off";
    const camText = state.camEnabled ? "Cam On" : "Cam Off";
    el.localLabel.textContent = `${name} · ${micText} · ${camText}`;
  }

  function updateMediaButtons() {
    el.toggleMicBtn.classList.toggle("off", !state.micEnabled);
    el.toggleMicBtn.querySelector("span").textContent = state.micEnabled ? "Mic On" : "Mic Off";
    el.toggleCamBtn.classList.toggle("off", !state.camEnabled);
    el.toggleCamBtn.querySelector("span").textContent = state.camEnabled ? "Cam On" : "Cam Off";
    el.toggleSpeakerBtn.classList.toggle("off", state.speakerMuted);
    el.toggleSpeakerBtn.querySelector("span").textContent = state.speakerMuted
      ? "Speaker Muted"
      : "Speaker On";
    el.toggleSpeakerBtn.firstChild.textContent = state.speakerMuted ? "🔇 " : "🔊 ";
    updateLocalLabel();
  }

  function toggleSpeaker() {
    state.speakerMuted = !state.speakerMuted;
    for (const audioEl of state.attachedAudioEls.values()) {
      audioEl.muted = state.speakerMuted;
      if (!state.speakerMuted && audioEl.paused) {
        safePlayAudioEl(audioEl);
      }
    }
    updateMediaButtons();
    updateTapToHearOverlay();
  }

  async function toggleMic() {
    if (!state.room) return;
    const next = !state.micEnabled;
    try {
      await state.room.localParticipant.setMicrophoneEnabled(next);
      const lk = getLiveKit();
      let active = false;
      for (const pub of state.room.localParticipant.audioTrackPublications.values()) {
        if (pub.track && pub.track.kind === lk.Track.Kind.Audio && !pub.isMuted) {
          active = true;
          break;
        }
      }
      state.micEnabled = next ? active : false;
      if (!state.micEnabled) {
        el.micSilenceHint.textContent = "";
      }
    } catch (err) {
      showNotice(`Could not toggle microphone (${err.name}: ${err.message}).`, true, {
        dismissible: true,
      });
    }
    updateMediaButtons();
  }

  async function toggleCam() {
    if (!state.room) return;
    const next = !state.camEnabled;
    try {
      const lk = getLiveKit();
      if (next && state.room.localParticipant.videoTrackPublications.size === 0) {
        await publishVideoWithFallback(state.room, lk);
      } else {
        await state.room.localParticipant.setCameraEnabled(
          next,
          { resolution: lk.VideoPresets.h360.resolution },
          {
            simulcast: false,
            videoCodec: "vp8",
            videoEncoding: {
              maxBitrate: 450000,
              maxFramerate: 20,
            },
            degradationPreference: "maintain-framerate",
          }
        );
      }
      let hasVideo = false;
      for (const pub of state.room.localParticipant.videoTrackPublications.values()) {
        if (pub.track && pub.track.kind === lk.Track.Kind.Video && !pub.isMuted) {
          pub.track.attach(el.localVideo);
          el.localVideo.muted = true;
          el.localVideo.play().catch(() => {});
          hasVideo = true;
        }
      }
      state.camEnabled = next ? hasVideo : false;
      el.localPlaceholder.classList.toggle("hidden", state.camEnabled && hasVideo);
    } catch (err) {
      showNotice(`Could not toggle camera (${err.name}: ${err.message}).`, true, {
        dismissible: true,
      });
    }
    updateMediaButtons();
  }

  async function pushConfigUpdate() {
    if (!state.connected || !state.roomId || !state.peerId) return;
    const seq = ++state.configSeq;

    const updates = {
      peer_id: state.peerId,
      hear_language: el.hearLangSelect.value,
      voice: el.voiceSelect.value,
      profile_id: el.profileSelect.value,
      ducking_enabled: el.duckingToggle.checked,
      ducking_gain: DEFAULT_DUCKING_GAIN,
    };

    let httpSucceeded = false;
    try {
      const res = await fetch(`/api/room/${encodeURIComponent(state.roomId)}/config`, {
        method: "POST",
        headers: buildHeaders(),
        body: JSON.stringify({
          ...updates,
          access_code: el.accessCodeInput.value.trim() || undefined,
        }),
      });
      if (seq !== state.configSeq) return; // Stale response; ignore
      if (res.ok) {
        const roomState = await res.json();
        renderRoomState(roomState);
        httpSucceeded = true;
      } else {
        const body = await res.json().catch(() => ({}));
        showNotice(body.detail || `Config update failed (${res.status})`, true, {
          dismissible: true,
        });
      }
    } catch (err) {
      if (seq !== state.configSeq) return;
      showNotice(`Config HTTP update failed (${err.message}); trying data channel.`, true, {
        dismissible: true,
      });
    }

    if (!httpSucceeded && seq === state.configSeq && state.room && state.room.localParticipant) {
      try {
        const bytes = state.encoder.encode(JSON.stringify(updates));
        await state.room.localParticipant.publishData(bytes, {
          reliable: true,
          topic: "lk.control",
        });
      } catch {
        // Error notice already shown above
      }
    }
  }

  async function copyInviteLink() {
    const roomId = el.roomIdInput.value.trim() || "client-demo-1";
    const myHear = el.hearLangSelect.value || "en";
    const oppositeHear = myHear === "ur" ? "en" : "ur";
    const url = new URL(window.location.href);
    url.search = "";
    url.searchParams.set("room", roomId);
    url.searchParams.set("hear", oppositeHear);

    const text = url.toString();
    try {
      await navigator.clipboard.writeText(text);
      const prev = el.copyInviteBtn.textContent;
      el.copyInviteBtn.textContent = "✅ Copied!";
      setTimeout(() => {
        el.copyInviteBtn.textContent = prev;
      }, 1800);
    } catch {
      prompt("Copy invite link for the other person:", text);
    }
  }

  async function leaveCall() {
    if (state.room) {
      const room = state.room;
      state.room = null;
      await room.disconnect();
    }
    cleanupLocalState(false);
  }

  function cleanupLocalState(preserveErrorStatus = false) {
    state.connected = false;
    state.joining = false;
    state.room = null;
    state.micEnabled = false;
    state.camEnabled = false;
    state.remotePeerIds.clear();
    stopMicAnalyser();
    if (state.metricsTimer) {
      clearInterval(state.metricsTimer);
      state.metricsTimer = null;
    }
    hideStatusAlert(false);
    state.activeAlertKey = "";
    state.dismissedAlertKey = "";
    for (const audioEl of state.attachedAudioEls.values()) {
      audioEl.remove();
    }
    state.attachedAudioEls.clear();
    el.audioSink.innerHTML = "";
    el.remoteVideo.srcObject = null;
    el.localVideo.srcObject = null;
    el.remoteTile.classList.remove("speaking");
    el.localTile.classList.remove("speaking");
    el.remotePlaceholder.classList.remove("hidden");
    const placeholderText = el.remotePlaceholder.querySelector("p");
    if (placeholderText) placeholderText.textContent = "Waiting for remote participant video…";
    el.localPlaceholder.classList.remove("hidden");
    el.tapToHearBtn.classList.add("hidden");
    el.joinBtn.classList.remove("hidden");
    el.leaveBtn.classList.add("hidden");
    el.toggleMicBtn.disabled = true;
    el.toggleCamBtn.disabled = true;
    el.roomIdInput.disabled = false;
    el.displayNameInput.disabled = false;
    el.micSilenceHint.textContent = "";
    if (state.passthroughNoticeShown) {
      showNotice("");
      state.passthroughNoticeShown = false;
    }
    el.roomStateSummary.textContent = "Room: idle";
    updateQualityBadge("unknown");
    updateMediaButtons();
    if (!preserveErrorStatus) {
      setStatus("idle", "Ready · Click Join");
    }
  }

  // Bind UI events
  el.joinBtn.addEventListener("click", joinCall);
  el.leaveBtn.addEventListener("click", leaveCall);
  el.toggleMicBtn.addEventListener("click", toggleMic);
  el.toggleCamBtn.addEventListener("click", toggleCam);
  el.toggleSpeakerBtn.addEventListener("click", toggleSpeaker);
  el.copyInviteBtn.addEventListener("click", copyInviteLink);
  el.tapToHearBtn.addEventListener("click", unlockPlaybackFromGesture);
  el.dismissStatusAlertBtn.addEventListener("click", () => hideStatusAlert(true));
  el.dismissNoticeBtn.addEventListener("click", () => showNotice(""));
  el.passthroughSwitchBtn.addEventListener("click", () => {
    const target = el.passthroughSwitchBtn.dataset.targetLang || "ur";
    if (el.hearLangSelect.querySelector(`option[value="${target}"]`)) {
      el.hearLangSelect.value = target;
      pushConfigUpdate();
    }
  });

  if (el.openSettingsBtn && el.closeSettingsBtn) {
    el.openSettingsBtn.addEventListener("click", () => {
      const open = el.controlsPanel.classList.toggle("open");
      el.openSettingsBtn.setAttribute("aria-expanded", String(open));
    });
    el.closeSettingsBtn.addEventListener("click", () => {
      el.controlsPanel.classList.remove("open");
      el.openSettingsBtn.setAttribute("aria-expanded", "false");
    });
  }

  el.hearLangSelect.addEventListener("change", pushConfigUpdate);
  el.voiceSelect.addEventListener("change", pushConfigUpdate);
  el.profileSelect.addEventListener("change", pushConfigUpdate);
  el.duckingToggle.addEventListener("change", pushConfigUpdate);

  // Unlock autoplay ONLY when audio is actually blocked AND speaker is NOT muted!
  document.addEventListener("click", (evt) => {
    if (el.toggleSpeakerBtn && el.toggleSpeakerBtn.contains(evt.target)) {
      return;
    }
    if (state.room && !state.speakerMuted && !state.room.canPlaybackAudio) {
      unlockPlaybackFromGesture();
    }
  });

  checkSecureContextHint();
  loadMetadata();
})();
