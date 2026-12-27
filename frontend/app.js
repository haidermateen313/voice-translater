/* Real-Time Voice Translator — Apple FaceTime / Host Studio Client
 *
 * ISOLATION, QUALITY & ROLE ARCHITECTURE:
 * - Default `/` (or ?role=host) = HOST STUDIO with master controls (languages, tone, mix %, latency).
 * - `?role=guest&room=<id>` = CLEAN CLIENT VIEW (zero host controls, zero metrics, zero copy-link).
 * - `autoSubscribe: false` + `adaptiveStream: false` + `dynacast: false` (prevents double-audio & paused video).
 * - Native codec negotiation (prefers H.264 / browser default, falls back to VP8) + single-layer 360p.
 * - Studio mic capture: 48 kbps Opus, dtx=false, red=true, voiceIsolation=false (kills watery static).
 */

(() => {
  "use strict";

  const RTL_RE = /[\u0591-\u07FF\uFB1D-\uFDFD\uFE70-\uFEFC]/;
  const PEER_ID_STORAGE_KEY = "vt_peer_id";
  const HOST_TOKEN_PREFIX = "vt_host_token_";
  const RECONNECT_DELAYS_MS = [0, 300, 800, 1500, 3000, 5000, 8000, 10000, 10000, 10000];
  const LATENCY_LABELS = {
    150: "Instant (150ms)",
    250: "Fast (250ms)",
    400: "Balanced (400ms)",
    650: "Patient (650ms)",
  };

  const urlParams = new URLSearchParams(window.location.search);
  const IS_GUEST = (urlParams.get("role") || "").trim().toLowerCase() === "guest";
  const ROLE = IS_GUEST ? "guest" : "host";

  document.body.classList.toggle("role-guest", IS_GUEST);
  document.body.classList.toggle("role-host", !IS_GUEST);

  const state = {
    role: ROLE,
    room: null,
    connected: false,
    joining: false,
    roomId: "",
    peerId: "",
    displayName: "",
    hostToken: "",
    botIdentity: "translator-bot",
    expectedAudioTrack: "",
    micEnabled: false,
    camEnabled: false,
    speakerMuted: false,
    mixPercent: 0,
    vadSilenceMs: 250,
    passthroughNoticeShown: false,
    configSeq: 0,
    dismissedAlertKey: "",
    activeAlertKey: "",
    metricsTimer: null,
    resTimer: null,
    statusAlertTimer: null,
    analyserCleanup: null,
    encoder: new TextEncoder(),
    decoder: new TextDecoder(),
    attachedAudioEls: new Map(),
    remotePeerIds: new Set(),
  };

  const el = {
    statusDot: document.getElementById("statusDot"),
    connLabel: document.getElementById("connLabel"),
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
    remoteResBadge: document.getElementById("remoteResBadge"),
    localLabel: document.getElementById("localLabel"),
    micMeterFill: document.getElementById("micMeterFill"),
    tapToHearBtn: document.getElementById("tapToHearBtn"),
    guestJoinCard: document.getElementById("guestJoinCard"),
    guestNameInput: document.getElementById("guestNameInput"),
    guestJoinBtn: document.getElementById("guestJoinBtn"),
    toggleMicBtn: document.getElementById("toggleMicBtn"),
    toggleCamBtn: document.getElementById("toggleCamBtn"),
    toggleSpeakerBtn: document.getElementById("toggleSpeakerBtn"),
    joinBtn: document.getElementById("joinBtn"),
    leaveBtn: document.getElementById("leaveBtn"),
    roomIdInput: document.getElementById("roomIdInput"),
    displayNameInput: document.getElementById("displayNameInput"),
    accessCodeInput: document.getElementById("accessCodeInput"),
    hearLangSelect: document.getElementById("hearLangSelect"),
    guestHearLangSelect: document.getElementById("guestHearLangSelect"),
    voiceSelect: document.getElementById("voiceSelect"),
    profileSelect: document.getElementById("profileSelect"),
    mixValueLabel: document.getElementById("mixValueLabel"),
    mixSegmented: document.getElementById("mixSegmented"),
    mixRangeInput: document.getElementById("mixRangeInput"),
    latencyValueLabel: document.getElementById("latencyValueLabel"),
    latencySegmented: document.getElementById("latencySegmented"),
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
      throw new Error("livekit-client bundle not loaded. Check frontend/vendor/livekit-client.umd.min.js.");
    }
    return lk;
  }

  function getOrCreateTabPeerId(displayName) {
    const key = `${PEER_ID_STORAGE_KEY}_${state.role}`;
    try {
      const existing = sessionStorage.getItem(key);
      if (existing && /^[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,63}$/.test(existing)) {
        return existing;
      }
    } catch {
      // sessionStorage may be blocked
    }
    const slug = (displayName || state.role)
      .toLowerCase()
      .replace(/[^a-z0-9_-]+/g, "-")
      .replace(/^-+|-+$/g, "")
      .slice(0, 20) || state.role;
    const rand =
      window.crypto && crypto.getRandomValues
        ? Array.from(crypto.getRandomValues(new Uint8Array(4)))
            .map((b) => b.toString(16).padStart(2, "0"))
            .join("")
        : Math.floor(Math.random() * 0xffffffff).toString(16).padStart(8, "0");
    const peerId = `${slug}-${rand}`;
    try {
      sessionStorage.setItem(key, peerId);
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
    el.connLabel.textContent = label;
  }

  function updateQualityBadge(quality) {
    if (IS_GUEST) return;
    const map = {
      excellent: { level: 4, text: "Excellent" },
      good: { level: 3, text: "Good" },
      poor: { level: 1, text: "Poor" },
      lost: { level: 0, text: "Lost" },
      unknown: { level: 0, text: "—" },
    };
    const info = map[String(quality || "unknown").toLowerCase()] || map.unknown;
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
    if (!IS_GUEST && options.switchLang) {
      el.passthroughSwitchBtn.textContent =
        options.switchLang === "ur" ? "Switch Client to English" : "Switch Client to Urdu";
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
      el.statusAlertText.textContent = alert.message || "Translation reconnected.";
      el.statusAlertBanner.classList.remove("hidden");
      state.statusAlertTimer = setTimeout(() => hideStatusAlert(false), 2500);
      return;
    }

    if (key && key === state.dismissedAlertKey) return;

    if (type === "gemini_error" || code) {
      state.activeAlertKey = key;
      if (state.statusAlertTimer) {
        clearTimeout(state.statusAlertTimer);
        state.statusAlertTimer = null;
      }
      const rateLimited = Boolean(alert.rate_limited) || code === "rate_limit_429";
      if (rateLimited) {
        el.statusAlertBanner.className = "banner banner-row banner-error";
        el.statusAlertText.textContent = IS_GUEST
          ? "Translation service is briefly busy. Please wait a moment."
          : "Gemini API Limit Full (429) — quota reached. Wait briefly or upgrade to Paid Tier.";
      } else if (code === "invalid_config_1007") {
        el.statusAlertBanner.className = "banner banner-row banner-error";
        el.statusAlertText.textContent =
          alert.message || "Translation configuration error (1007).";
      } else {
        el.statusAlertBanner.className = "banner banner-row banner-warn";
        el.statusAlertText.textContent = IS_GUEST
          ? "Reconnecting audio translation…"
          : alert.message || "Gemini connection dropped — auto-reconnecting…";
      }
      el.statusAlertBanner.classList.remove("hidden");
    }
  }

  function showMediaWarning(msg) {
    if (msg) el.mediaWarningText.textContent = msg;
    el.mediaWarningBanner.classList.remove("hidden");
  }

  function detectDirection(text, langHint) {
    if (langHint === "ur" || langHint === "ar") return "rtl";
    if (text && RTL_RE.test(text)) return "rtl";
    return "ltr";
  }

  function updateCaption(targetEl, text, langHint) {
    if (!text) return;
    targetEl.textContent = text;
    targetEl.dir = detectDirection(text, langHint);
  }

  function buildHeaders(includeHostToken = false) {
    const headers = { "Content-Type": "application/json" };
    const code = el.accessCodeInput ? el.accessCodeInput.value.trim() : "";
    if (code) headers["X-Access-Code"] = code;
    if (includeHostToken && state.hostToken) {
      headers["X-Host-Token"] = state.hostToken;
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
        `Opened over plain HTTP (${location.origin}). Browsers require HTTPS for camera and microphone.`
      );
    }
  }

  function updateMixUI(percent) {
    const pct = Math.max(0, Math.min(15, Math.round(Number(percent) || 0)));
    state.mixPercent = pct;
    if (el.mixRangeInput) el.mixRangeInput.value = String(pct);
    if (el.mixValueLabel) {
      el.mixValueLabel.textContent = pct === 0 ? "Off (0%)" : `${pct}%`;
    }
    if (el.mixSegmented) {
      for (const btn of el.mixSegmented.querySelectorAll(".seg-btn")) {
        btn.classList.toggle("active", Number(btn.dataset.mix) === pct);
      }
    }
  }

  function updateLatencyUI(ms) {
    const val = Math.max(100, Math.min(2000, Math.round(Number(ms) || 250)));
    state.vadSilenceMs = val;
    if (el.latencyValueLabel) {
      el.latencyValueLabel.textContent = LATENCY_LABELS[val] || `${val}ms`;
    }
    if (el.latencySegmented) {
      for (const btn of el.latencySegmented.querySelectorAll(".seg-btn")) {
        btn.classList.toggle("active", Number(btn.dataset.ms) === val);
      }
    }
  }

  function applyUrlParams() {
    const roomParam = (urlParams.get("room") || "").trim();
    const hearParam = (urlParams.get("hear") || "").trim().toLowerCase();
    const nameParam = (urlParams.get("name") || "").trim();

    if (roomParam) {
      el.roomIdInput.value = roomParam;
      try {
        const savedToken = sessionStorage.getItem(HOST_TOKEN_PREFIX + roomParam);
        if (!IS_GUEST && savedToken) state.hostToken = savedToken;
      } catch {
        // Ignore
      }
    }
    if (nameParam) {
      el.displayNameInput.value = nameParam;
      if (el.guestNameInput) el.guestNameInput.value = nameParam;
    } else if (IS_GUEST && el.guestNameInput && !el.guestNameInput.value) {
      el.guestNameInput.value = "Guest";
    }
    if (!IS_GUEST && hearParam && el.hearLangSelect.querySelector(`option[value="${hearParam}"]`)) {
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
        if (el.modeBadge) {
          el.modeBadge.textContent = `${health.duplex_mode} · ${health.swap_mode}`;
        }
        if (!state.connected && !state.joining) {
          setStatus("idle", IS_GUEST ? "Ready" : "Ready · Click Join");
        }
        if (!IS_GUEST && !health.gemini_key_configured) {
          showNotice("GEMINI_API_KEY is not configured yet in .env.", true, { dismissible: true });
        }
      }

      if (langRes.ok) {
        const data = await langRes.json();
        const langs = data.languages || {};
        const populateLangSelect = (selectEl, defaultCode) => {
          if (!selectEl) return;
          selectEl.innerHTML = "";
          for (const [code, info] of Object.entries(langs)) {
            if (code === "auto") continue;
            const opt = document.createElement("option");
            opt.value = code;
            opt.textContent = `${info.name} (${info.native})`;
            selectEl.appendChild(opt);
          }
          if (langs[defaultCode]) selectEl.value = defaultCode;
        };
        // Smart defaults for Host Studio: Host hears Urdu, Client hears English.
        populateLangSelect(el.hearLangSelect, "ur");
        populateLangSelect(el.guestHearLangSelect, "en");
      }

      applyUrlParams();

      if (voiceRes.ok) {
        const data = await voiceRes.json();
        const voices = data.voices || ["auto"];
        el.voiceSelect.innerHTML = "";
        for (const voice of voices) {
          const opt = document.createElement("option");
          opt.value = voice;
          opt.textContent = voice === "auto" ? "Auto (Natural Voice Match)" : voice;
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
            opt.textContent = p.name || p.id;
            el.profileSelect.appendChild(opt);
          }
        }
      }
    } catch (err) {
      showNotice(`Unable to reach server: ${err.message}`, true, { dismissible: true });
    }
  }

  function removeAudioElementsByKey(key) {
    const existing = state.attachedAudioEls.get(key);
    if (existing) {
      existing.remove();
      state.attachedAudioEls.delete(key);
    }
    for (const node of Array.from(el.audioSink.querySelectorAll("audio"))) {
      if (node.dataset.trackSid === key) node.remove();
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
        // Retry overlay remains visible if blocked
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

  function updateRemoteResBadge() {
    if (IS_GUEST || !el.remoteResBadge) return;
    const w = el.remoteVideo.videoWidth || 0;
    const h = el.remoteVideo.videoHeight || 0;
    if (w > 0 && h > 0) {
      el.remoteResBadge.textContent = `${w}×${h}`;
      el.remoteResBadge.classList.remove("hidden");
    } else {
      el.remoteResBadge.classList.add("hidden");
    }
  }

  function maybeSubscribePublication(lk, publication, participant) {
    if (!participant || !publication) return;
    const isBot = participant.identity === state.botIdentity;
    const pubName = publication.trackName || "";
    const kind = publication.kind;

    // 1. Remote HUMAN video only — NEVER raw mic audio!
    if (!isBot && kind === lk.Track.Kind.Video) {
      publication.setSubscribed(true);
      return;
    }

    // 2. Bot's translated audio ONLY for `to:<my_identity>`
    if (isBot && kind === lk.Track.Kind.Audio && pubName === state.expectedAudioTrack) {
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
      // CRITICAL: Avoid resetting mobile video decoder to black on Reconnected!
      const incomingId = track.mediaStreamTrack && track.mediaStreamTrack.id;
      const curSrc = el.remoteVideo.srcObject;
      const alreadyBound =
        incomingId &&
        curSrc &&
        typeof curSrc.getVideoTracks === "function" &&
        curSrc.getVideoTracks().some((t) => t.id === incomingId && t.readyState === "live");

      if (!alreadyBound) {
        track.attach(el.remoteVideo);
      }
      el.remoteVideo.muted = true;
      el.remoteVideo.onloadedmetadata = () => {
        el.remoteVideo.play().catch(() => {});
        updateRemoteResBadge();
      };
      el.remoteVideo.play().catch(() => {});
      el.remotePlaceholder.classList.add("hidden");
      el.remoteLabel.textContent = participant.name || (IS_GUEST ? "Host" : "Client");
      updateRemoteResBadge();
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
        if (existing.paused && !state.speakerMuted) safePlayAudioEl(existing);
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
      // Only detach & show placeholder if this exact track is the one currently rendered.
      const detachedId = track.mediaStreamTrack && track.mediaStreamTrack.id;
      const curSrc = el.remoteVideo.srcObject;
      const currentLiveIds =
        curSrc && typeof curSrc.getVideoTracks === "function"
          ? curSrc.getVideoTracks().filter((t) => t.readyState === "live").map((t) => t.id)
          : [];
      track.detach(el.remoteVideo);
      const remaining = currentLiveIds.filter((id) => id !== detachedId);
      if (remaining.length === 0) {
        el.remotePlaceholder.classList.remove("hidden");
        updateRemoteResBadge();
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
    if (el.roomStateSummary) {
      const passthrough = data.passthrough ? " · passthrough" : "";
      el.roomStateSummary.textContent = `Room: ${data.room_id || state.roomId} · ${count} connected${passthrough}`;
    }
    if (el.modeBadge && data.duplex_mode) {
      el.modeBadge.textContent = `${data.duplex_mode} · ${data.swap_mode || ""}`.trim();
    }
    const placeholderText = el.remotePlaceholder.querySelector("p");
    if (placeholderText && state.connected) {
      placeholderText.textContent =
        count <= 1
          ? IS_GUEST
            ? "Waiting for host to join…"
            : "Waiting for client to join…"
          : "Waiting for video…";
    }
    if ("status_alert" in data) {
      renderStatusAlert(data.status_alert);
    }

    // Sync Host Controls from authoritative room state
    if (!IS_GUEST) {
      if (data.default_host_hear_language && el.hearLangSelect) {
        el.hearLangSelect.value = data.default_host_hear_language;
      }
      if (data.default_guest_hear_language && el.guestHearLangSelect) {
        el.guestHearLangSelect.value = data.default_guest_hear_language;
      }
      if (data.profile_id && el.profileSelect && el.profileSelect.querySelector(`option[value="${data.profile_id}"]`)) {
        el.profileSelect.value = data.profile_id;
      }
      if (data.voice && el.voiceSelect && el.voiceSelect.querySelector(`option[value="${data.voice}"]`)) {
        el.voiceSelect.value = data.voice;
      }
      if (typeof data.ducking_enabled === "boolean" || typeof data.ducking_gain === "number") {
        const pct = data.ducking_enabled ? Math.round((data.ducking_gain || 0) * 100) : 0;
        updateMixUI(pct);
      }
      if (typeof data.vad_silence_duration_ms === "number") {
        updateLatencyUI(data.vad_silence_duration_ms);
      }

      if (data.passthrough) {
        const cur = data.default_guest_hear_language || "en";
        const switchTo = cur === "ur" ? "en" : "ur";
        showNotice(
          `Passthrough ON — both sides are set to ${cur.toUpperCase()}. Switch one side to translate live.`,
          true,
          { switchLang: switchTo }
        );
        state.passthroughNoticeShown = true;
      } else if (state.passthroughNoticeShown) {
        showNotice("");
        state.passthroughNoticeShown = false;
      }
    }
  }

  async function pollMetrics() {
    if (IS_GUEST) return;
    try {
      const res = await fetch("/api/metrics", { headers: buildHeaders(false) });
      if (!res.ok) return;
      const m = await res.json();
      const ttfa =
        m.ttfa_ms && m.ttfa_ms.latest != null
          ? `${Math.round(m.ttfa_ms.latest)} ms`
          : "—";
      el.ttfaBadge.textContent = `Latency: ${ttfa}`;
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
        el.micMeterFill.style.width = `${Math.min(100, Math.round(vol * 140))}%`;
        rafId = requestAnimationFrame(tick);
      };
      rafId = requestAnimationFrame(tick);
      state.analyserCleanup = () => {
        active = false;
        if (rafId) cancelAnimationFrame(rafId);
        try { analyser.cleanup(); } catch { /* ignore */ }
        el.micMeterFill.style.width = "0%";
      };
    } catch {
      // Optional UX polish
    }
  }

  function stopMicAnalyser() {
    if (state.analyserCleanup) {
      state.analyserCleanup();
      state.analyserCleanup = null;
    }
  }

  async function publishVideoWithFallback(room, lk) {
    // Prefer native hardware H.264 / browser default first, then VP8 fallback.
    const attempts = [
      { videoCodec: "h264" },
      { videoCodec: "vp8" },
      {},
    ];
    let lastErr = null;
    for (const codecOpt of attempts) {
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
          videoEncoding: {
            maxBitrate: 450000,
            maxFramerate: 20,
          },
          degradationPreference: "maintain-framerate",
          ...codecOpt,
        });
        videoTrack.attach(el.localVideo);
        el.localVideo.muted = true;
        el.localVideo.play().catch(() => {});
        el.localPlaceholder.classList.add("hidden");
        return true;
      } catch (err) {
        lastErr = err;
        if (videoTrack) {
          try { videoTrack.stop(); } catch { /* ignore */ }
        }
      }
    }
    throw lastErr || new Error("Failed to publish camera track.");
  }

  async function joinCall() {
    const roomId = (el.roomIdInput.value || "").trim() || "client-demo-1";
    const displayName = IS_GUEST
      ? (el.guestNameInput && el.guestNameInput.value.trim()) || "Guest"
      : (el.displayNameInput.value || "").trim() || "Host";

    if (state.joining) return;
    state.joining = true;
    el.joinBtn.disabled = true;
    if (el.guestJoinBtn) el.guestJoinBtn.disabled = true;
    setStatus("connecting", "Connecting…");
    showNotice("");

    try {
      const lk = getLiveKit();
      const tabPeerId = getOrCreateTabPeerId(displayName);
      const tokenBody = {
        room_id: roomId,
        display_name: displayName,
        peer_id: tabPeerId,
        role: state.role,
        hear_language: IS_GUEST ? "en" : el.hearLangSelect.value,
        voice: IS_GUEST ? "auto" : el.voiceSelect.value,
        profile_id: IS_GUEST ? "default_client_call" : el.profileSelect.value,
        ducking_enabled: !IS_GUEST && state.mixPercent > 0,
        ducking_gain: IS_GUEST ? 0.0 : state.mixPercent / 100.0,
        access_code: el.accessCodeInput ? el.accessCodeInput.value.trim() || undefined : undefined,
      };

      const tokenRes = await fetch("/api/token", {
        method: "POST",
        headers: buildHeaders(false),
        body: JSON.stringify(tokenBody),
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
      if (!IS_GUEST && info.host_token) {
        state.hostToken = info.host_token;
        try {
          sessionStorage.setItem(HOST_TOKEN_PREFIX + info.room_id, info.host_token);
        } catch {
          // Ignore
        }
      }
      if (el.expectedTrackCode) el.expectedTrackCode.textContent = state.expectedAudioTrack;
      updateLocalLabel();

      if (info.bot_status && info.bot_status.status === "offline") {
        showNotice(
          info.bot_status.detail || "Translator service is currently offline.",
          true,
          { dismissible: true }
        );
      }

      const reconnectPolicy = {
        nextRetryDelayInMs: (ctx) => {
          if (ctx.retryCount >= RECONNECT_DELAYS_MS.length) return null;
          return RECONNECT_DELAYS_MS[ctx.retryCount] + Math.floor(Math.random() * 250);
        },
      };

      // CRITICAL: autoSubscribe=false (no double audio), adaptiveStream=false & dynacast=false
      // (stops single-layer video pausing silently on resize/mobile).
      const room = new lk.Room({
        adaptiveStream: false,
        dynacast: false,
        stopMicTrackOnMute: false,
        reconnectPolicy,
        audioCaptureDefaults: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          voiceIsolation: false,
        },
        publishDefaults: {
          audioPreset: { maxBitrate: 48000 },
          dtx: false,
          red: true,
          simulcast: false,
          videoSimulcastLayers: [],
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
          showNotice("Translator disconnected — end call and rejoin.", true, { dismissible: true });
          return;
        }
        state.remotePeerIds.delete(participant.identity);
        if (state.remotePeerIds.size === 0) {
          el.remotePlaceholder.classList.remove("hidden");
          const p = el.remotePlaceholder.querySelector("p");
          if (p) p.textContent = IS_GUEST ? "Waiting for host…" : "Waiting for client…";
          el.remoteLabel.textContent = "Remote Participant";
          updateRemoteResBadge();
        }
      });

      room.on(lk.RoomEvent.ConnectionQualityChanged, (quality, participant) => {
        if (participant && participant.isLocal) updateQualityBadge(quality);
      });

      room.on(lk.RoomEvent.ActiveSpeakersChanged, (speakers) => {
        const localSpeaking = speakers.some((s) => s.isLocal);
        const remoteSpeaking = speakers.some(
          (s) => !s.isLocal && s.identity !== state.botIdentity
        );
        el.localTile.classList.toggle("speaking", localSpeaking);
        el.remoteTile.classList.toggle("speaking", remoteSpeaking);
        if (localSpeaking) el.micSilenceHint.textContent = "";
      });

      room.on(lk.RoomEvent.LocalAudioSilenceDetected, () => {
        if (state.micEnabled) {
          el.micSilenceHint.textContent = "No mic audio detected — check your microphone.";
        }
      });

      room.on(lk.RoomEvent.Reconnecting, () => setStatus("connecting", "Reconnecting…"));

      room.on(lk.RoomEvent.Reconnected, () => {
        setStatus("connected", "Connected");
        scanExistingParticipants(lk, room);
        el.remoteVideo.play().catch(() => {});
      });

      room.on(lk.RoomEvent.DataReceived, (payload, participant, _kind, topic) => {
        // Strictly trust bot-originated data packets only.
        if (!participant || participant.identity !== state.botIdentity) return;
        try {
          const msg = JSON.parse(state.decoder.decode(payload));
          if (topic === "lk.translation") {
            if (msg.target_peer_id && state.peerId && msg.target_peer_id !== state.peerId) return;
            const srcText = msg.input_text || msg.input_transcript || "";
            const outText = msg.output_text || msg.output_transcript || "";
            if (srcText) updateCaption(el.sourceCaption, srcText, msg.source_lang);
            if (outText) updateCaption(el.translatedCaption, outText, msg.target_lang);
          } else if (topic === "lk.control") {
            renderRoomState(msg);
          } else if (topic === "lk.status") {
            renderStatusAlert(msg);
          }
        } catch {
          // Ignore malformed packets
        }
      });

      room.on(lk.RoomEvent.Connected, () => scanExistingParticipants(lk, room));
      room.on(lk.RoomEvent.AudioPlaybackStatusChanged, () => updateTapToHearOverlay());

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

      room.on(lk.RoomEvent.Disconnected, () => cleanupLocalState(false));

      await room.connect(info.livekit_url, info.token, { autoSubscribe: false });
      state.connected = true;
      setStatus("connected", "Connected");

      el.joinBtn.classList.add("hidden");
      if (el.guestJoinCard) el.guestJoinCard.classList.add("hidden");
      el.leaveBtn.classList.remove("hidden");
      el.toggleMicBtn.disabled = false;
      el.toggleCamBtn.disabled = false;
      el.roomIdInput.disabled = true;
      el.displayNameInput.disabled = true;
      updateLocalLabel();

      await unlockPlaybackFromGesture();
      scanExistingParticipants(lk, room);

      if (!IS_GUEST) {
        if (state.metricsTimer) clearInterval(state.metricsTimer);
        state.metricsTimer = setInterval(pollMetrics, 2500);
        pollMetrics();
        // Push initial Host Studio presets cleanly so Guest inherits them immediately.
        pushHostControls();
      }

      if (state.resTimer) clearInterval(state.resTimer);
      state.resTimer = setInterval(updateRemoteResBadge, 2000);

      // Acquire mic & camera without blocking End Call.
      enableLocalMedia(room, lk);
    } catch (err) {
      setStatus("error", "Connection failed");
      showNotice(err.message || String(err), true, { dismissible: true });
      if (state.room) {
        const oldRoom = state.room;
        state.room = null;
        try { await oldRoom.disconnect(); } catch { /* ignore */ }
      }
      cleanupLocalState(true);
    } finally {
      state.joining = false;
      el.joinBtn.disabled = false;
      if (el.guestJoinBtn) el.guestJoinBtn.disabled = false;
    }
  }

  async function enableLocalMedia(room, lk) {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      state.micEnabled = false;
      state.camEnabled = false;
      updateMediaButtons();
      showMediaWarning("Camera/mic require HTTPS (or localhost).");
      return;
    }

    const errors = [];
    let micPublished = false;
    let camPublished = false;

    // 1. Studio Microphone (48 kbps Opus, dtx=false, red=true, voiceIsolation=false)
    let audioTrack = null;
    try {
      try {
        audioTrack = await lk.createLocalAudioTrack({
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          voiceIsolation: false,
        });
      } catch {
        audioTrack = await lk.createLocalAudioTrack();
      }
      if (!state.connected || state.room !== room) {
        audioTrack.stop();
        return;
      }
      await room.localParticipant.publishTrack(audioTrack, {
        audioPreset: { maxBitrate: 48000 },
        dtx: false,
        red: true,
      });
      micPublished = true;
      startMicAnalyser(lk, audioTrack);
    } catch (err) {
      if (audioTrack) {
        try { audioTrack.stop(); } catch { /* ignore */ }
      }
      errors.push(`Microphone unavailable (${err.name}).`);
    }

    // 2. Camera (single-layer h360, H.264 -> VP8 -> default fallback)
    if (state.connected && state.room === room) {
      try {
        await publishVideoWithFallback(room, lk);
        camPublished = true;
      } catch (err) {
        el.localPlaceholder.classList.remove("hidden");
        errors.push(`Camera unavailable (${err.name}).`);
      }
    }

    state.micEnabled = micPublished;
    state.camEnabled = camPublished;
    updateMediaButtons();

    if (errors.length > 0) {
      showMediaWarning(errors.join(" "));
    } else {
      el.mediaWarningBanner.classList.add("hidden");
    }
  }

  function updateLocalLabel() {
    const name = state.displayName || (IS_GUEST ? "You" : el.displayNameInput.value.trim() || "Host");
    if (!state.connected) {
      el.localLabel.textContent = name;
      return;
    }
    el.localLabel.textContent = `${name} · ${state.micEnabled ? "Mic On" : "Mic Off"}`;
  }

  function updateMediaButtons() {
    el.toggleMicBtn.classList.toggle("off", !state.micEnabled);
    el.toggleMicBtn.querySelector(".btn-label").textContent = state.micEnabled ? "Mic On" : "Mic Off";
    el.toggleCamBtn.classList.toggle("off", !state.camEnabled);
    el.toggleCamBtn.querySelector(".btn-label").textContent = state.camEnabled ? "Cam On" : "Cam Off";
    el.toggleSpeakerBtn.classList.toggle("off", state.speakerMuted);
    el.toggleSpeakerBtn.querySelector(".btn-label").textContent = state.speakerMuted ? "Muted" : "Speaker";
    updateLocalLabel();
  }

  function toggleSpeaker() {
    state.speakerMuted = !state.speakerMuted;
    for (const audioEl of state.attachedAudioEls.values()) {
      audioEl.muted = state.speakerMuted;
      if (!state.speakerMuted && audioEl.paused) safePlayAudioEl(audioEl);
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
      if (!state.micEnabled) el.micSilenceHint.textContent = "";
    } catch (err) {
      showNotice(`Could not toggle microphone (${err.name}).`, true, { dismissible: true });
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
            videoEncoding: { maxBitrate: 450000, maxFramerate: 20 },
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
      showNotice(`Could not toggle camera (${err.name}).`, true, { dismissible: true });
    }
    updateMediaButtons();
  }

  async function pushHostControls() {
    if (IS_GUEST || !state.connected || !state.roomId) return;
    const seq = ++state.configSeq;

    const payload = {
      host_hear_language: el.hearLangSelect.value,
      guest_hear_language: el.guestHearLangSelect.value,
      profile_id: el.profileSelect.value,
      voice: el.voiceSelect.value,
      ducking_enabled: state.mixPercent > 0,
      ducking_gain: state.mixPercent / 100.0,
      vad_silence_duration_ms: state.vadSilenceMs,
      access_code: el.accessCodeInput ? el.accessCodeInput.value.trim() || undefined : undefined,
      host_token: state.hostToken || undefined,
    };

    try {
      const res = await fetch(`/api/room/${encodeURIComponent(state.roomId)}/host-controls`, {
        method: "POST",
        headers: buildHeaders(true),
        body: JSON.stringify(payload),
      });
      if (seq !== state.configSeq) return;
      if (res.ok) {
        const roomState = await res.json();
        renderRoomState(roomState);
      } else {
        const body = await res.json().catch(() => ({}));
        showNotice(body.detail || `Host update failed (${res.status})`, true, { dismissible: true });
      }
    } catch (err) {
      if (seq !== state.configSeq) return;
      showNotice(`Host update failed: ${err.message}`, true, { dismissible: true });
    }
  }

  async function copyInviteLink() {
    const roomId = (el.roomIdInput.value || "").trim() || "client-demo-1";
    const url = new URL(window.location.href);
    url.search = "";
    url.searchParams.set("room", roomId);
    url.searchParams.set("role", "guest");

    const text = url.toString();
    const labelSpan = el.copyInviteBtn.querySelector("span");
    try {
      await navigator.clipboard.writeText(text);
      const prev = labelSpan.textContent;
      labelSpan.textContent = "Copied!";
      setTimeout(() => { labelSpan.textContent = prev; }, 1800);
    } catch {
      prompt("Copy clean client invite link:", text);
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
    if (state.metricsTimer) { clearInterval(state.metricsTimer); state.metricsTimer = null; }
    if (state.resTimer) { clearInterval(state.resTimer); state.resTimer = null; }
    hideStatusAlert(false);
    state.activeAlertKey = "";
    state.dismissedAlertKey = "";
    for (const audioEl of state.attachedAudioEls.values()) audioEl.remove();
    state.attachedAudioEls.clear();
    el.audioSink.innerHTML = "";
    el.remoteVideo.srcObject = null;
    el.localVideo.srcObject = null;
    el.remoteTile.classList.remove("speaking");
    el.localTile.classList.remove("speaking");
    el.remotePlaceholder.classList.remove("hidden");
    el.localPlaceholder.classList.remove("hidden");
    el.tapToHearBtn.classList.add("hidden");
    updateRemoteResBadge();
    if (!IS_GUEST) el.joinBtn.classList.remove("hidden");
    if (IS_GUEST && el.guestJoinCard) el.guestJoinCard.classList.remove("hidden");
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
    if (el.roomStateSummary) el.roomStateSummary.textContent = "Room: idle";
    updateQualityBadge("unknown");
    updateMediaButtons();
    if (!preserveErrorStatus) {
      setStatus("idle", IS_GUEST ? "Ready" : "Ready · Click Join");
    }
  }

  // Bind events
  el.joinBtn.addEventListener("click", joinCall);
  if (el.guestJoinBtn) el.guestJoinBtn.addEventListener("click", joinCall);
  if (el.guestNameInput) {
    el.guestNameInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") joinCall();
    });
  }
  el.leaveBtn.addEventListener("click", leaveCall);
  el.toggleMicBtn.addEventListener("click", toggleMic);
  el.toggleCamBtn.addEventListener("click", toggleCam);
  el.toggleSpeakerBtn.addEventListener("click", toggleSpeaker);
  el.copyInviteBtn.addEventListener("click", copyInviteLink);
  el.tapToHearBtn.addEventListener("click", unlockPlaybackFromGesture);
  el.dismissStatusAlertBtn.addEventListener("click", () => hideStatusAlert(true));
  el.dismissNoticeBtn.addEventListener("click", () => showNotice(""));
  el.passthroughSwitchBtn.addEventListener("click", () => {
    const target = el.passthroughSwitchBtn.dataset.targetLang || "en";
    if (el.guestHearLangSelect.querySelector(`option[value="${target}"]`)) {
      el.guestHearLangSelect.value = target;
      pushHostControls();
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

  // Host live controls bindings
  if (!IS_GUEST) {
    el.hearLangSelect.addEventListener("change", pushHostControls);
    el.guestHearLangSelect.addEventListener("change", pushHostControls);
    el.profileSelect.addEventListener("change", pushHostControls);
    el.voiceSelect.addEventListener("change", pushHostControls);

    if (el.mixSegmented) {
      el.mixSegmented.addEventListener("click", (e) => {
        const btn = e.target.closest(".seg-btn");
        if (!btn) return;
        updateMixUI(btn.dataset.mix);
        pushHostControls();
      });
    }
    if (el.mixRangeInput) {
      el.mixRangeInput.addEventListener("input", () => updateMixUI(el.mixRangeInput.value));
      el.mixRangeInput.addEventListener("change", pushHostControls);
    }
    if (el.latencySegmented) {
      el.latencySegmented.addEventListener("click", (e) => {
        const btn = e.target.closest(".seg-btn");
        if (!btn) return;
        updateLatencyUI(btn.dataset.ms);
        pushHostControls();
      });
    }
  }

  // Unlock autoplay ONLY when audio is actually blocked AND speaker is NOT muted!
  document.addEventListener("click", (evt) => {
    if (el.toggleSpeakerBtn && el.toggleSpeakerBtn.contains(evt.target)) return;
    if (state.room && !state.speakerMuted && !state.room.canPlaybackAudio) {
      unlockPlaybackFromGesture();
    }
  });

  updateMixUI(0);
  updateLatencyUI(250);
  checkSecureContextHint();
  loadMetadata();
})();
