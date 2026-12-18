/* Echo Notes — Desktop Web UI (zero external dependencies) */

const state = {
  settings: null,
  devices: { system_devices: [], mic_devices: [] },
  templates: [],
  whisperModels: [],
  engines: [], // the installed AI engines
  meetings: [],
  selectedMeeting: null,
  isRecording: false,
  isPaused: false,
  liveSegments: [],
  transcriptSourceFilter: "all",
  isEditingNotes: false,
  ws: null,
};

// --- Utilities ---
const $ = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function formatTime(seconds) {
  const total = Math.max(0, Math.floor(seconds || 0));
  const h = String(Math.floor(total / 3600)).padStart(2, "0");
  const m = String(Math.floor((total % 3600) / 60)).padStart(2, "0");
  const s = String(total % 60).padStart(2, "0");
  return `${h}:${m}:${s}`;
}

function formatDurationShort(seconds) {
  const total = Math.max(0, Math.round(seconds || 0));
  if (total < 60) return `${total}s`;
  const mins = Math.floor(total / 60);
  const secs = total % 60;
  if (mins < 60) return secs > 0 ? `${mins}m ${secs}s` : `${mins}m`;
  const hrs = Math.floor(mins / 60);
  return `${hrs}h ${mins % 60}m`;
}

function formatDateLabel(iso) {
  try {
    const d = new Date(iso);
    return d.toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "numeric",
      minute: "2-digit",
    });
  } catch {
    return iso;
  }
}

function showToast(message, type = "info") {
  const el = document.createElement("div");
  el.className = `toast ${type === "error" ? "toast-error" : type === "success" ? "toast-success" : ""}`;
  el.textContent = message;
  $("toast-container").appendChild(el);
  setTimeout(() => el.remove(), 3800);
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || detail;
    } catch {}
    throw new Error(detail);
  }
  return res.json();
}

// --- AI engine ---
function currentEngine() {
  const id = state.settings?.ai_engine || "local";
  return state.engines.find((e) => e.id === id) || { id, label: id, company: null, warning: null };
}

// Said wherever text is about to be summarized or asked about, so it is clear where it goes
function engineDescription() {
  const e = currentEngine();
  return e.company
    ? `with ${e.label} (sends your transcript to ${e.company})`
    : "with your local AI server";
}

async function loadEngines() {
  try {
    state.engines = (await api("/api/engines")).engines;
  } catch (err) {
    console.error(err);
  }
}

// --- Offline Markdown Renderer (with interactive checkboxes) ---
function renderMarkdown(md) {
  if (!md || !md.trim()) {
    return `<p class="muted-text">No structured notes generated yet. Click <strong>Generate Notes</strong> above to summarize this transcript.</p>`;
  }

  const lines = md.replace(/\r\n/g, "\n").split("\n");
  let html = "";
  let inUl = false;
  let inOl = false;
  let inCode = false;
  let taskIdx = 0;

  const closeLists = () => {
    if (inUl) { html += "</ul>"; inUl = false; }
    if (inOl) { html += "</ol>"; inOl = false; }
  };

  const inline = (text) => {
    let s = escapeHtml(text);
    s = s.replace(/`([^`]+)`/g, "<code>$1</code>");
    s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    s = s.replace(/__([^_]+)__/g, "<strong>$1</strong>");
    s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    s = s.replace(/_([^_]+)_/g, "<em>$1</em>");
    return s;
  };

  for (const rawLine of lines) {
    const line = rawLine.trimEnd();
    if (line.startsWith("```")) {
      closeLists();
      if (!inCode) {
        html += "<pre><code>";
        inCode = true;
      } else {
        html += "</code></pre>";
        inCode = false;
      }
      continue;
    }
    if (inCode) {
      html += escapeHtml(rawLine) + "\n";
      continue;
    }

    if (!line.trim()) {
      closeLists();
      continue;
    }

    const hMatch = line.match(/^(#{1,4})\s+(.*)$/);
    if (hMatch) {
      closeLists();
      const lvl = hMatch[1].length;
      html += `<h${lvl}>${inline(hMatch[2])}</h${lvl}>`;
      continue;
    }

    if (line.startsWith("> ")) {
      closeLists();
      html += `<blockquote>${inline(line.slice(2))}</blockquote>`;
      continue;
    }

    if (/^[-*_]{3,}$/.test(line.trim())) {
      closeLists();
      html += "<hr/>";
      continue;
    }

    const taskMatch = line.match(/^\s*[-*]\s+\[([ xX])\]\s+(.*)$/);
    if (taskMatch) {
      if (inOl) { html += "</ol>"; inOl = false; }
      if (!inUl) { html += "<ul>"; inUl = true; }
      const checked = taskMatch[1].toLowerCase() === "x";
      const idx = taskIdx++;
      html += `<li class="task-item ${checked ? "checked" : ""}">
        <input type="checkbox" data-task-idx="${idx}" ${checked ? "checked" : ""} />
        <span>${inline(taskMatch[2])}</span>
      </li>`;
      continue;
    }

    const ulMatch = line.match(/^\s*[-*+]\s+(.*)$/);
    if (ulMatch) {
      if (inOl) { html += "</ol>"; inOl = false; }
      if (!inUl) { html += "<ul>"; inUl = true; }
      html += `<li>${inline(ulMatch[1])}</li>`;
      continue;
    }

    const olMatch = line.match(/^\s*\d+\.\s+(.*)$/);
    if (olMatch) {
      if (inUl) { html += "</ul>"; inUl = false; }
      if (!inOl) { html += "<ol>"; inOl = true; }
      html += `<li>${inline(olMatch[1])}</li>`;
      continue;
    }

    closeLists();
    html += `<p>${inline(line)}</p>`;
  }

  closeLists();
  if (inCode) html += "</code></pre>";
  return html;
}

// --- Views ---
function showRecorderView() {
  $("recorder-view").classList.add("active");
  $("detail-view").classList.remove("active");
  document.querySelectorAll(".meeting-item").forEach((el) => el.classList.remove("active"));
}

function showDetailView() {
  $("recorder-view").classList.remove("active");
  $("detail-view").classList.add("active");
}

// --- WebSocket Live Feed ---
function connectWebSocket() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/live`);
  state.ws = ws;

  ws.onmessage = (event) => {
    try {
      const msg = JSON.parse(event.data);
      handleWsMessage(msg);
    } catch {}
  };

  ws.onclose = () => {
    setTimeout(connectWebSocket, 1800);
  };
}

function handleWsMessage(msg) {
  if (msg.type === "init") {
    state.isRecording = !!msg.recording;
    state.isPaused = !!msg.paused;
    updateRecorderControlsUI();
    if (msg.meeting) {
      $("rec-title-input").value = msg.meeting.title || "";
      $("live-jottings").value = msg.meeting.jottings || "";
      state.liveSegments = msg.meeting.transcript || [];
      renderLiveTranscript();
    }
    $("rec-timer").textContent = formatTime(msg.elapsed || 0);
    // Catch up on passes that finished while the page was not listening
    for (const id of Object.keys(queuedSummaries())) runQueuedSummary(id);
    if (state.selectedMeeting?.redo?.state === "pending") {
      refreshAfterRedo(state.selectedMeeting.id);
    }
  } else if (msg.type === "redo") {
    handleRedoMessage(msg);
  } else if (msg.type === "levels") {
    $("sys-meter-fill").style.width = `${Math.min(100, Math.round((msg.system || 0) * 100))}%`;
    $("mic-meter-fill").style.width = `${Math.min(100, Math.round((msg.mic || 0) * 100))}%`;
    $("rec-timer").textContent = formatTime(msg.elapsed || 0);
  } else if (msg.type === "segment") {
    state.liveSegments.push(msg.segment);
    appendSegmentElement($("live-transcript-feed"), msg.segment, state.liveSegments.length === 1);
    $("live-segment-count").textContent = `${state.liveSegments.length} segments`;
  } else if (msg.type === "transcribing") {
    $("transcribing-badge").classList.toggle("hidden", !(msg.pending > 0));
  } else if (msg.type === "status") {
    state.isRecording = !!msg.recording;
    state.isPaused = !!msg.paused;
    updateRecorderControlsUI();
    if (!state.isRecording) {
      $("sys-meter-fill").style.width = "0%";
      $("mic-meter-fill").style.width = "0%";
      $("transcribing-badge").classList.add("hidden");
    }
  } else if (msg.type === "warning") {
    showToast(msg.message, "error");
  }
}

// `naming` ({suggestions, pending}) makes the speaker label clickable
function buildSegmentEl(seg, naming = null) {
  const row = document.createElement("div");
  row.className = "segment-row";
  const pillClass =
    seg.source === "mic"
      ? "speaker-mic"
      : seg.source === "file"
      ? "speaker-file"
      : "speaker-system";
  row.innerHTML = `
    <div class="segment-header">
      ${
        naming
          ? `<button type="button" class="speaker-pill speaker-btn ${pillClass}" data-speaker="${escapeHtml(seg.speaker)}"
              title="${naming.pending ? "Available when the accurate pass finishes" : "Name this speaker"}"
              ${naming.pending ? "disabled" : ""}>${escapeHtml(seg.speaker)}</button>`
          : `<span class="speaker-pill ${pillClass}">${escapeHtml(seg.speaker)}</span>`
      }
      ${
        naming?.suggestions?.[seg.speaker]
          ? `<span class="speaker-suggestion">${escapeHtml(naming.suggestions[seg.speaker])}?</span>`
          : ""
      }
      <span class="segment-ts">${formatTime(seg.timestamp)}</span>
    </div>
    <div class="segment-text">${escapeHtml(seg.text)}</div>
  `;
  return row;
}

function appendSegmentElement(container, seg, clearPlaceholder = false) {
  if (clearPlaceholder || container.querySelector(".placeholder-state")) {
    container.innerHTML = "";
  }
  container.appendChild(buildSegmentEl(seg));
  container.scrollTop = container.scrollHeight;
}

function renderLiveTranscript() {
  const feed = $("live-transcript-feed");
  $("live-segment-count").textContent = `${state.liveSegments.length} segments`;
  if (!state.liveSegments.length) {
    feed.innerHTML = `
      <div class="placeholder-state">
        <div class="placeholder-icon">
          <svg width="36" height="36" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
            <path d="M2 10v3M6 6v11M10 3v18M14 8v7M18 5v13M22 10v3"/>
          </svg>
        </div>
        <h4>${state.isRecording ? "Listening for speech..." : "Listening to any audio on your PC"}</h4>
        <p>${
          state.isRecording
            ? "Play audio on your computer or speak into your mic — transcript lines will appear here automatically."
            : "Hit <strong>Start Listening</strong> during a Zoom, Teams, Meet, Discord call, or any video/podcast. Echo Notes captures your speakers/headphones and mic, transcribes them on this PC with Whisper, and writes clean Markdown notes with the AI engine chosen in Settings."
        }</p>
      </div>`;
    return;
  }
  feed.innerHTML = "";
  for (const seg of state.liveSegments) {
    feed.appendChild(buildSegmentEl(seg));
  }
  feed.scrollTop = feed.scrollHeight;
}

function updateRecorderControlsUI() {
  const startBtn = $("start-rec-btn");
  const pauseBtn = $("pause-rec-btn");
  const stopBtn = $("stop-rec-btn");
  const badge = $("rec-status-badge");
  const timer = $("rec-timer");

  if (state.isRecording) {
    startBtn.classList.add("hidden");
    pauseBtn.classList.remove("hidden");
    stopBtn.classList.remove("hidden");
    pauseBtn.textContent = state.isPaused ? "Resume" : "Pause";
    badge.className = state.isPaused ? "badge badge-paused" : "badge badge-live";
    badge.textContent = state.isPaused ? "Paused" : "Recording Live";
    timer.classList.toggle("live", !state.isPaused);
  } else {
    startBtn.classList.remove("hidden");
    pauseBtn.classList.add("hidden");
    stopBtn.classList.add("hidden");
    badge.className = "badge badge-idle";
    badge.textContent = "Ready";
    timer.classList.remove("live");
  }

  $("toggle-system-audio").disabled = state.isRecording;
  $("toggle-mic-audio").disabled = state.isRecording;
  $("sys-device-select").disabled = state.isRecording;
  $("mic-device-select").disabled = state.isRecording;
}

function formatMB(bytes) {
  const mb = bytes / (1024 * 1024);
  return mb >= 1024 ? `${(mb / 1024).toFixed(1)} GB` : `${Math.round(mb)} MB`;
}

// The failure banner: the reason from the server (first line, cut short), then what to check
function downloadErrorText(error) {
  let reason = String(error || "").split("\n")[0].trim().replace(/\.+$/, "");
  if (!reason) reason = "unknown error";
  if (reason.length > 120) reason = reason.slice(0, 119) + "\u2026";
  return `Could not download the speech model: ${reason}. ` +
    "Check your internet connection and free disk space, then try again.";
}

// First launch: the speech model downloads once; show how far it is, or why it failed.
function renderWhisperDownload(w) {
  const banner = $("whisper-banner");
  const dl = w.download || {};
  const downloading = !!dl.active;
  const failed = !downloading && !!dl.error && !w.loaded;
  banner.classList.toggle("hidden", !downloading && !failed);
  banner.classList.toggle("whisper-banner-error", failed);
  $("whisper-banner-spinner").classList.toggle("hidden", !downloading);
  $("whisper-retry-btn").classList.toggle("hidden", !failed);
  if (downloading) {
    const total = dl.total_bytes || 0;
    const percent = total ? Math.min(100, Math.floor((dl.done_bytes / total) * 100)) : 0;
    $("whisper-banner-text").textContent = total
      ? `Downloading the speech model (one time only): ${formatMB(dl.done_bytes)} of ${formatMB(total)} (${percent}%)`
      : "Downloading the speech model (one time only)...";
  } else if (failed) {
    $("whisper-banner-text").textContent = downloadErrorText(dl.error);
  }
  return downloading ? "downloading" : failed ? "failed" : "";
}

// --- Load Initial Data ---
async function refreshHealth() {
  try {
    const h = await api("/api/health");
    const w = h.whisper;
    const wDot = $("whisper-dot");
    const wText = $("whisper-status-text");
    const download = renderWhisperDownload(w);
    if (download === "downloading") {
      wDot.className = "dot dot-warn";
      wText.textContent = "Downloading model...";
    } else if (download === "failed") {
      wDot.className = "dot dot-warn";
      wText.textContent = "Model not downloaded";
    } else if (w.loading) {
      wDot.className = "dot dot-warn";
      wText.textContent = "Loading model...";
    } else if (w.loaded) {
      wDot.className = "dot dot-ok";
      wText.textContent = `${w.model} (${w.device.toUpperCase()})`;
    } else {
      wDot.className = "dot dot-ok";
      wText.textContent = `${state.settings?.whisper_model || "small.en"} (${w.cuda_available ? "GPU ready" : "CPU"})`;
    }

    const ai = h.ai;
    const aiDot = $("ai-dot");
    const aiText = $("ai-status-text");
    if (!ai) {
      aiDot.className = "dot dot-warn";
      aiText.textContent = "Choose in Settings";
    } else if (ai.id !== "local") {
      aiDot.className = ai.available ? "dot dot-ok" : "dot dot-warn";
      aiText.textContent = ai.available ? ai.label : `${ai.label} (not installed)`;
    } else {
      aiDot.className = ai.server === "ready" ? "dot dot-ok" : "dot dot-warn";
      aiText.textContent =
        ai.server === "ready" ? ai.model : ai.server === "loading" ? "Loading model..." : "Offline";
    }
  } catch (err) {
    console.error("Health check failed:", err);
  }
}

async function loadDevices() {
  try {
    const d = await api("/api/devices");
    state.devices = d;

    const sysSel = $("sys-device-select");
    sysSel.innerHTML = `<option value="">Default Output (Auto Loopback)</option>`;
    for (const dev of d.system_devices) {
      const opt = document.createElement("option");
      opt.value = String(dev.index);
      opt.textContent = dev.is_default ? `★ ${dev.name}` : dev.name;
      sysSel.appendChild(opt);
    }
    if (state.settings?.system_device_index != null) {
      sysSel.value = String(state.settings.system_device_index);
    }

    const micSel = $("mic-device-select");
    micSel.innerHTML = `<option value="">Default Microphone (Auto)</option>`;
    for (const dev of d.mic_devices) {
      const opt = document.createElement("option");
      opt.value = String(dev.index);
      opt.textContent = dev.is_default ? `★ ${dev.name}` : dev.name;
      micSel.appendChild(opt);
    }
    if (state.settings?.mic_device_index != null) {
      micSel.value = String(state.settings.mic_device_index);
    }
  } catch (err) {
    showToast(`Could not load audio devices: ${err.message}`, "error");
  }
}

async function loadTemplatesAndSettings() {
  const [tplData, settings] = await Promise.all([
    api("/api/templates"),
    api("/api/settings"),
  ]);
  state.templates = tplData.templates;
  state.whisperModels = tplData.whisper_models;
  state.settings = settings;

  const populateTpl = (selectEl) => {
    selectEl.innerHTML = "";
    for (const t of state.templates) {
      const opt = document.createElement("option");
      opt.value = t.id;
      opt.textContent = t.name;
      selectEl.appendChild(opt);
    }
  };
  populateTpl($("rec-template-select"));
  populateTpl($("detail-template-select"));
  $("rec-template-select").value = settings.default_template || "meeting";

  $("toggle-system-audio").checked = settings.capture_system;
  $("toggle-mic-audio").checked = settings.capture_mic;
  $("sys-source-card").classList.toggle("disabled", !settings.capture_system);
  $("mic-source-card").classList.toggle("disabled", !settings.capture_mic);
}

async function loadMeetings(query = "") {
  try {
    const list = await api(`/api/meetings${query ? `?q=${encodeURIComponent(query)}` : ""}`);
    state.meetings = list;
    renderMeetingsList();
  } catch (err) {
    console.error(err);
  }
}

function renderMeetingsList() {
  const container = $("meetings-list");
  if (!state.meetings.length) {
    container.innerHTML = `<div class="empty-list">No meetings yet.<br/>Hit <strong>New Recording</strong> to start!</div>`;
    return;
  }

  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  const startOfYesterday = new Date(startOfToday - 86400000);
  const startOfWeek = new Date(startOfToday - 6 * 86400000);

  const groups = { Today: [], Yesterday: [], "This Week": [], Earlier: [] };
  for (const m of state.meetings) {
    const d = new Date(m.created_at);
    if (d >= startOfToday) groups.Today.push(m);
    else if (d >= startOfYesterday) groups.Yesterday.push(m);
    else if (d >= startOfWeek) groups["This Week"].push(m);
    else groups.Earlier.push(m);
  }

  container.innerHTML = "";
  for (const [label, items] of Object.entries(groups)) {
    if (!items.length) continue;
    const hdr = document.createElement("div");
    hdr.className = "list-group-label";
    hdr.textContent = label;
    container.appendChild(hdr);

    for (const m of items) {
      const el = document.createElement("div");
      el.className = `meeting-item ${state.selectedMeeting?.id === m.id ? "active" : ""}`;
      el.innerHTML = `
        <div class="meeting-item-title">${escapeHtml(m.title)}</div>
        <div class="meeting-item-meta">
          <span>${formatDateLabel(m.created_at)}</span>
          <span>•</span>
          <span>${formatDurationShort(m.duration_seconds)}</span>
          ${m.has_notes ? "" : "<span>• Draft</span>"}
        </div>
        ${m.preview ? `<div class="meeting-item-preview">${escapeHtml(m.preview)}</div>` : ""}
      `;
      el.addEventListener("click", () => openMeeting(m.id));
      container.appendChild(el);
    }
  }
}

// --- Recording Actions ---
async function startRecording() {
  const capture_system = $("toggle-system-audio").checked;
  const capture_mic = $("toggle-mic-audio").checked;
  const sysVal = $("sys-device-select").value;
  const micVal = $("mic-device-select").value;

  $("start-rec-btn").disabled = true;
  $("rec-warnings").classList.add("hidden");
  try {
    const res = await api("/api/recording/start", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        title: $("rec-title-input").value,
        template: $("rec-template-select").value,
        capture_system,
        capture_mic,
        system_device_index: sysVal === "" ? null : Number(sysVal),
        mic_device_index: micVal === "" ? null : Number(micVal),
      }),
    });
    state.isRecording = true;
    state.isPaused = false;
    state.liveSegments = [];
    updateRecorderControlsUI();
    renderLiveTranscript();

    if (res.warnings && res.warnings.length) {
      $("rec-warnings").textContent = res.warnings.join(" • ");
      $("rec-warnings").classList.remove("hidden");
    }
    showToast("Listening to audio locally...", "success");
    refreshHealth();
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    $("start-rec-btn").disabled = false;
  }
}

async function togglePauseRecording() {
  try {
    if (state.isPaused) {
      await api("/api/recording/resume", { method: "POST" });
      state.isPaused = false;
    } else {
      await api("/api/recording/pause", { method: "POST" });
      state.isPaused = true;
    }
    updateRecorderControlsUI();
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function stopRecording() {
  $("stop-rec-btn").disabled = true;
  $("stop-rec-btn").textContent = "Finishing...";
  try {
    // Sync final jottings
    await api("/api/recording/jotting", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ jottings: $("live-jottings").value }),
    });

    const savedMeeting = await api("/api/recording/stop", { method: "POST" });
    state.isRecording = false;
    state.isPaused = false;
    updateRecorderControlsUI();
    $("rec-timer").textContent = "00:00:00";
    $("rec-title-input").value = "";
    $("live-jottings").value = "";
    state.liveSegments = [];
    renderLiveTranscript();

    if (state.settings?.auto_summarize) {
      queueAutoSummary(savedMeeting.id, { auto_title: true });
      showToast("Recording saved. Notes follow once the accurate pass finishes.", "success");
    } else {
      showToast("Recording saved to Markdown.", "success");
    }
    await loadMeetings($("search-input").value);
    await openMeeting(savedMeeting.id);
    await runQueuedSummary(savedMeeting.id);
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    $("stop-rec-btn").disabled = false;
    $("stop-rec-btn").textContent = "Stop & Summarize";
  }
}

let jottingTimer = null;
function scheduleJottingSync() {
  if (!state.isRecording) return;
  clearTimeout(jottingTimer);
  jottingTimer = setTimeout(() => {
    api("/api/recording/jotting", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ jottings: $("live-jottings").value }),
    }).catch(() => {});
  }, 500);
}

// --- Meeting Detail & Summarization ---
async function openMeeting(meetingId) {
  try {
    const rec = await api(`/api/meetings/${meetingId}`);
    state.selectedMeeting = rec;
    state.isEditingNotes = false;
    renderMeetingDetail();
    showDetailView();
    renderMeetingsList();
    // The pass may have finished while this was loading
    if (rec.redo?.state === "pending" && redoFinished(redoProgress[rec.id])) {
      await refreshAfterRedo(rec.id);
    }
  } catch (err) {
    showToast(err.message, "error");
  }
}

function renderMeetingDetail() {
  const m = state.selectedMeeting;
  if (!m) return;

  $("detail-title-input").value = m.title;
  $("detail-template-select").value = m.template || "meeting";
  $("detail-seg-badge").textContent = String(m.transcript.length);

  const sourcesText = (m.sources || [])
    .map((s) => (s === "system" ? "System Audio" : s === "mic" ? "Mic" : s))
    .join(" + ");

  $("detail-meta-bar").innerHTML = `
    <span>${formatDateLabel(m.created_at)}</span>
    <span>•</span>
    <span>${formatDurationShort(m.duration_seconds)}</span>
    ${sourcesText ? `<span>•</span><span>${escapeHtml(sourcesText)}</span>` : ""}
    ${m.model ? `<span>•</span><span>Model: ${escapeHtml(m.model)}</span>` : ""}
  `;

  $("notes-rendered").innerHTML = renderMarkdown(m.notes);
  $("notes-editor").value = m.notes || "";
  $("notes-rendered").classList.toggle("hidden", state.isEditingNotes);
  $("notes-editor").classList.toggle("hidden", !state.isEditingNotes);
  $("save-notes-btn").classList.toggle("hidden", !state.isEditingNotes);
  $("toggle-edit-notes-btn").textContent = state.isEditingNotes ? "Cancel Edit" : "Edit Markdown";
  $("summarize-btn").textContent = m.notes ? "Re-summarize" : "Generate Notes";

  const hasJottings = !!(m.jottings && m.jottings.trim());
  $("detail-jottings-box").classList.toggle("hidden", !hasJottings);
  $("detail-jottings-input").value = m.jottings || "";

  renderRedoBanner();
  renderDetailTranscript();
  resetAskChat();
}

function renderDetailTranscript() {
  const m = state.selectedMeeting;
  if (!m) return;
  renderTranslateBar();
  const q = $("transcript-filter-input").value.trim().toLowerCase();
  const src = state.transcriptSourceFilter;
  const feed = $("detail-transcript-feed");

  const filtered = m.transcript.filter((seg) => {
    if (src !== "all" && seg.source !== src) return false;
    if (q && !seg.text.toLowerCase().includes(q) && !seg.speaker.toLowerCase().includes(q)) {
      return false;
    }
    return true;
  });

  const pending = m.redo?.state === "pending";
  if (!filtered.length) {
    const message =
      pending && !m.transcript.length
        ? "The transcript appears when the accurate pass finishes."
        : "No transcript segments match this filter.";
    feed.innerHTML = `<div class="empty-list">${message}</div>`;
    return;
  }
  feed.innerHTML = "";
  for (const seg of filtered) {
    const row = buildSegmentEl(seg, { suggestions: m.suggestions, pending });
    appendTranslation(row, seg);
    feed.appendChild(row);
  }
}

async function runSummarize(meetingId, extraOpts = {}) {
  const banner = $("summarize-banner");
  const bannerText = $("summarize-banner-text");
  const btn = $("summarize-btn");
  const onScreen = state.selectedMeeting?.id === meetingId;
  if (onScreen) {
    banner.classList.remove("hidden");
    bannerText.textContent = `Generating structured notes ${engineDescription()}...`;
    btn.disabled = true;
  }

  let streamed = "";
  try {
    const res = await fetch(`/api/meetings/${meetingId}/summarize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        // Otherwise the meeting's own template, not the one of whatever is open
        template: onScreen ? $("detail-template-select").value : null,
        custom_instructions: onScreen ? $("custom-instructions-input").value : "",
        auto_title: !!extraOpts.auto_title,
      }),
    });

    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";

      for (const part of parts) {
        if (!part.startsWith("data: ")) continue;
        const payload = JSON.parse(part.slice(6));
        if (payload.type === "title") {
          if (state.selectedMeeting?.id === meetingId) {
            state.selectedMeeting.title = payload.title;
            $("detail-title-input").value = payload.title;
          }
        } else if (payload.type === "token") {
          streamed += payload.token;
          if (state.selectedMeeting?.id === meetingId) {
            $("notes-rendered").innerHTML = renderMarkdown(streamed);
          }
        } else if (payload.type === "done") {
          if (state.selectedMeeting?.id === meetingId) {
            state.selectedMeeting = payload.meeting;
            renderMeetingDetail();
          }
          await loadMeetings($("search-input").value);
          showToast("Meeting notes generated & saved to Markdown!", "success");
        } else if (payload.type === "error") {
          throw new Error(payload.error);
        }
      }
    }
  } catch (err) {
    showToast(`Summarization failed: ${err.message}`, "error");
  } finally {
    banner.classList.add("hidden");
    btn.disabled = false;
    refreshHealth();
  }
}

// Interactive checkbox toggling directly updates the Markdown file
function handleTaskCheckboxToggle(e) {
  if (e.target.tagName !== "INPUT" || e.target.type !== "checkbox") return;
  const idx = Number(e.target.dataset.taskIdx);
  if (Number.isNaN(idx) || !state.selectedMeeting) return;

  let current = 0;
  const updated = state.selectedMeeting.notes.replace(
    /^(\s*[-*]\s+\[)([ xX])(\]\s+)/gm,
    (match, pre, mark, post) => {
      if (current++ === idx) {
        return `${pre}${e.target.checked ? "x" : " "}${post}`;
      }
      return match;
    }
  );
  state.selectedMeeting.notes = updated;
  $("notes-rendered").innerHTML = renderMarkdown(updated);
  api(`/api/meetings/${state.selectedMeeting.id}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ notes: updated }),
  }).catch((err) => showToast(err.message, "error"));
}

// --- Ask Meeting AI ---
function resetAskChat() {
  $("ask-messages").innerHTML = `
    <div class="ask-welcome">
      <h4>Ask anything about this meeting</h4>
      <p>Answers ${escapeHtml(engineDescription())}, from this meeting's notes and transcript.</p>
      <div class="quick-prompts">
        <button class="quick-prompt-btn">What were all the action items and owners?</button>
        <button class="quick-prompt-btn">Summarize the main decisions made.</button>
        <button class="quick-prompt-btn">Were any deadlines or dates mentioned?</button>
        <button class="quick-prompt-btn">Draft a short follow-up email based on this call.</button>
      </div>
    </div>`;
}

async function sendAskQuestion(question) {
  const m = state.selectedMeeting;
  if (!m || !question.trim()) return;

  const box = $("ask-messages");
  const welcome = box.querySelector(".ask-welcome");
  if (welcome) welcome.remove();

  const userBubble = document.createElement("div");
  userBubble.className = "chat-bubble chat-user";
  userBubble.textContent = question;
  box.appendChild(userBubble);

  const aiBubble = document.createElement("div");
  aiBubble.className = "chat-bubble chat-ai markdown-body";
  aiBubble.innerHTML = `<span class="spinner-xs"></span> Thinking...`;
  box.appendChild(aiBubble);
  box.scrollTop = box.scrollHeight;

  $("ask-submit-btn").disabled = true;
  let answer = "";
  try {
    const res = await fetch(`/api/meetings/${m.id}/ask`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const part of parts) {
        if (!part.startsWith("data: ")) continue;
        const payload = JSON.parse(part.slice(6));
        if (payload.type === "token") {
          answer += payload.token;
          aiBubble.innerHTML = renderMarkdown(answer);
          box.scrollTop = box.scrollHeight;
        } else if (payload.type === "error") {
          throw new Error(payload.error);
        }
      }
    }
  } catch (err) {
    aiBubble.textContent = `Error: ${err.message}`;
  } finally {
    $("ask-submit-btn").disabled = false;
  }
}

// --- Settings Modal ---
function renderEngineFields() {
  const id = $("set-ai-engine").value;
  const engine = state.engines.find((e) => e.id === id);
  $("ai-engine-note").textContent =
    id === "local"
      ? "Text goes only to the server at the URL below."
      : engine
        ? `Sends your transcript to ${engine.company}.`
        : "Not installed on this PC.";
  $("ai-engine-warning").textContent = engine?.warning || "";
  $("ai-engine-warning").classList.toggle("hidden", !engine?.warning);
  $("ai-local-fields").classList.toggle("hidden", id !== "local");
}

function renderEnginePicker(selected) {
  const select = $("set-ai-engine");
  select.innerHTML = "";
  for (const engine of state.engines) {
    const opt = document.createElement("option");
    opt.value = engine.id;
    opt.textContent = !engine.company
      ? "Local (default)"
      : engine.company === engine.label
        ? engine.label
        : `${engine.label} (${engine.company})`;
    select.appendChild(opt);
  }
  // A chosen tool that has since gone stays chosen, so saving never switches engines silently
  if (!state.engines.some((e) => e.id === selected)) {
    const opt = document.createElement("option");
    opt.value = selected;
    opt.textContent = `${selected} (not installed)`;
    select.appendChild(opt);
  }
  select.value = selected;
  renderEngineFields();
}

async function openSettingsModal() {
  await Promise.all([refreshHealth(), loadEngines()]);
  const s = state.settings;
  $("set-notes-dir").value = s.notes_dir;
  $("set-save-audio").checked = !!s.save_audio;
  $("set-whisper-device").value = s.whisper_device;
  $("set-whisper-lang").value = s.whisper_language;
  $("set-chinese-script").value = s.chinese_script;
  renderSpokenLanguages(s.spoken_languages || []);
  loadSpeakerList();
  $("set-vad-threshold").value = String(s.vad_threshold);
  $("vad-val-label").textContent = String(s.vad_threshold);
  renderEnginePicker(s.ai_engine);
  $("set-llm-url").value = s.llm_url;
  $("set-llm-model").value = s.llm_model;
  $("set-llm-command").value = s.llm_server_command;
  $("set-auto-summarize").checked = !!s.auto_summarize;
  $("set-discord-webhook").value = s.discord_webhook;
  $("set-google-key").value = s.google_api_key;

  const wmSel = $("set-whisper-model");
  wmSel.innerHTML = "";
  for (const m of state.whisperModels) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = `${m.name} (${m.size})`;
    wmSel.appendChild(opt);
  }
  wmSel.value = s.whisper_model;

  $("whisper-preload-msg").textContent = "";
  $("settings-modal").classList.remove("hidden");
}

async function saveSettingsFromModal() {
  const updated = {
    ...state.settings,
    notes_dir: $("set-notes-dir").value.trim() || state.settings.notes_dir,
    save_audio: $("set-save-audio").checked,
    whisper_model: $("set-whisper-model").value,
    whisper_device: $("set-whisper-device").value,
    whisper_language: $("set-whisper-lang").value,
    spoken_languages: selectedSpokenLanguages(),
    chinese_script: $("set-chinese-script").value,
    vad_threshold: Number($("set-vad-threshold").value),
    ai_engine: $("set-ai-engine").value,
    llm_url: $("set-llm-url").value.trim() || "http://127.0.0.1:8080/v1",
    llm_model: $("set-llm-model").value.trim() || "qwen4-35b-a3b",
    llm_server_command: $("set-llm-command").value.trim(),
    auto_summarize: $("set-auto-summarize").checked,
    discord_webhook: $("set-discord-webhook").value.trim(),
    google_api_key: $("set-google-key").value.trim(),
    capture_system: $("toggle-system-audio").checked,
    capture_mic: $("toggle-mic-audio").checked,
    system_device_index:
      $("sys-device-select").value === "" ? null : Number($("sys-device-select").value),
    mic_device_index:
      $("mic-device-select").value === "" ? null : Number($("mic-device-select").value),
  };

  try {
    state.settings = await api("/api/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(updated),
    });
    $("settings-modal").classList.add("hidden");
    showToast("Settings saved.", "success");
    resetAskChat(); // it says which engine answers
    await Promise.all([refreshHealth(), loadMeetings($("search-input").value)]);
  } catch (err) {
    showToast(err.message, "error");
  }
}

// --- Event Listeners ---
function bindEvents() {
  bindSpeakerEvents();
  bindShareEvents();

  // Theme toggle
  const savedTheme = localStorage.getItem("echo_theme") || "dark";
  document.documentElement.setAttribute("data-theme", savedTheme);
  $("theme-toggle-btn").addEventListener("click", () => {
    const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("echo_theme", next);
  });

  $("new-recording-btn").addEventListener("click", () => {
    showRecorderView();
    if (!state.isRecording) {
      $("rec-title-input").focus();
    }
  });

  $("open-folder-btn").addEventListener("click", () => {
    api("/api/system/open-notes-folder", { method: "POST" }).catch((err) =>
      showToast(err.message, "error")
    );
  });

  // Import Audio File
  $("import-audio-btn").addEventListener("click", () => $("audio-file-input").click());
  $("audio-file-input").addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    e.target.value = "";
    showToast(`Importing "${file.name}"...`);
    const form = new FormData();
    form.append("file", file);
    try {
      const rec = await api(
        `/api/meetings/import-audio?template=${encodeURIComponent($("rec-template-select").value)}`,
        { method: "POST", body: form }
      );
      if (state.settings?.auto_summarize) queueAutoSummary(rec.id, { auto_title: false });
      await loadMeetings($("search-input").value);
      await openMeeting(rec.id);
      showToast("Audio imported. Transcribing locally...", "success");
      await runQueuedSummary(rec.id);
    } catch (err) {
      showToast(`Import failed: ${err.message}`, "error");
    }
  });

  // Search
  let searchDebounce = null;
  $("search-input").addEventListener("input", () => {
    clearTimeout(searchDebounce);
    searchDebounce = setTimeout(() => loadMeetings($("search-input").value), 200);
  });

  // Audio toggles
  $("toggle-system-audio").addEventListener("change", (e) => {
    $("sys-source-card").classList.toggle("disabled", !e.target.checked);
  });
  $("toggle-mic-audio").addEventListener("change", (e) => {
    $("mic-source-card").classList.toggle("disabled", !e.target.checked);
  });

  // Recording controls
  $("start-rec-btn").addEventListener("click", startRecording);
  $("pause-rec-btn").addEventListener("click", togglePauseRecording);
  $("stop-rec-btn").addEventListener("click", stopRecording);
  $("live-jottings").addEventListener("input", scheduleJottingSync);

  // Detail view tabs
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${btn.dataset.tab}`).classList.add("active");
    });
  });

  // Detail actions
  $("detail-title-input").addEventListener("blur", async () => {
    const m = state.selectedMeeting;
    const newTitle = $("detail-title-input").value.trim();
    if (!m || !newTitle || newTitle === m.title) return;
    try {
      state.selectedMeeting = await api(`/api/meetings/${m.id}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ title: newTitle }),
      });
      await loadMeetings($("search-input").value);
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  $("summarize-btn").addEventListener("click", () => {
    if (state.selectedMeeting) runSummarize(state.selectedMeeting.id);
  });

  $("toggle-edit-notes-btn").addEventListener("click", () => {
    state.isEditingNotes = !state.isEditingNotes;
    renderMeetingDetail();
  });

  $("save-notes-btn").addEventListener("click", async () => {
    if (!state.selectedMeeting) return;
    try {
      state.selectedMeeting = await api(`/api/meetings/${state.selectedMeeting.id}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ notes: $("notes-editor").value }),
      });
      state.isEditingNotes = false;
      renderMeetingDetail();
      await loadMeetings($("search-input").value);
      showToast("Notes saved.", "success");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  $("notes-rendered").addEventListener("change", handleTaskCheckboxToggle);

  $("copy-md-btn").addEventListener("click", async () => {
    const m = state.selectedMeeting;
    if (!m) return;
    const md = `# ${m.title}\n\n${m.notes || ""}`;
    await navigator.clipboard.writeText(md);
    showToast("Markdown copied to clipboard!", "success");
  });

  $("copy-transcript-btn").addEventListener("click", async () => {
    const m = state.selectedMeeting;
    if (!m) return;
    const txt = m.transcript
      .map((s) => `[${formatTime(s.timestamp)}] ${s.speaker}: ${s.text}`)
      .join("\n");
    await navigator.clipboard.writeText(txt);
    showToast("Transcript copied to clipboard!", "success");
  });

  $("reveal-file-btn").addEventListener("click", () => {
    if (!state.selectedMeeting) return;
    api(`/api/system/open-file/${state.selectedMeeting.id}`, { method: "POST" }).catch((err) =>
      showToast(err.message, "error")
    );
  });

  $("delete-meeting-btn").addEventListener("click", async () => {
    const m = state.selectedMeeting;
    if (!m) return;
    if (!confirm(`Delete "${m.title}" and its Markdown file permanently? Any saved recording of it is deleted too.`)) return;
    try {
      await api(`/api/meetings/${m.id}`, { method: "DELETE" });
      state.selectedMeeting = null;
      await loadMeetings($("search-input").value);
      showRecorderView();
      showToast("Meeting deleted.");
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  // Transcript filters
  $("transcript-filter-input").addEventListener("input", renderDetailTranscript);
  document.querySelectorAll(".filter-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll(".filter-pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      state.transcriptSourceFilter = pill.dataset.source;
      renderDetailTranscript();
    });
  });

  // Ask AI
  $("ask-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = $("ask-input").value.trim();
    if (!q) return;
    $("ask-input").value = "";
    sendAskQuestion(q);
  });

  $("ask-messages").addEventListener("click", (e) => {
    const btn = e.target.closest(".quick-prompt-btn");
    if (btn) sendAskQuestion(btn.textContent);
  });

  // Settings Modal & Quit
  $("settings-btn").addEventListener("click", openSettingsModal);
  $("quit-app-btn").addEventListener("click", async () => {
    if (state.isRecording && !confirm("A recording is in progress. Stop and quit Echo Notes?")) {
      return;
    }
    try {
      await api("/api/system/shutdown", { method: "POST" });
      state.isRecording = false; // saved by now: no second warning on closing
      showToast("Echo Notes stopped. You can close this window.");
      setTimeout(() => window.close(), 350);
    } catch {
      window.close();
    }
  });
  $("close-settings-btn").addEventListener("click", () => $("settings-modal").classList.add("hidden"));
  $("cancel-settings-btn").addEventListener("click", () => $("settings-modal").classList.add("hidden"));
  $("save-settings-btn").addEventListener("click", saveSettingsFromModal);
  $("set-vad-threshold").addEventListener("input", (e) => {
    $("vad-val-label").textContent = e.target.value;
  });

  $("preload-whisper-btn").addEventListener("click", async () => {
    $("preload-whisper-btn").disabled = true;
    $("whisper-preload-msg").textContent = "Loading / downloading model (first time may take ~30s)...";
    try {
      // Save model selection first
      state.settings.whisper_model = $("set-whisper-model").value;
      state.settings.whisper_device = $("set-whisper-device").value;
      await api("/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(state.settings),
      });
      const res = await api("/api/whisper/preload", { method: "POST" });
      $("whisper-preload-msg").textContent = `Ready: ${res.model} on ${res.device.toUpperCase()} (${res.compute_type})`;
      refreshHealth();
    } catch (err) {
      $("whisper-preload-msg").textContent = `Error: ${err.message}`;
    } finally {
      $("preload-whisper-btn").disabled = false;
    }
  });

  $("set-ai-engine").addEventListener("change", renderEngineFields);

  window.addEventListener("beforeunload", (e) => {
    if (!state.isRecording) return;
    e.preventDefault();
    e.returnValue = ""; // older browsers need this to show the warning
  });
}

// --- Boot ---
async function init() {
  bindEvents();
  await Promise.all([loadTemplatesAndSettings(), loadEngines()]);
  await Promise.all([loadDevices(), loadMeetings(), refreshHealth()]);
  connectWebSocket();
  setInterval(refreshHealth, 15000);
  // Poll every second while the speech model downloads so the numbers move, and for the
  // first 10 seconds after page load so a download that starts at launch shows up at once
  const pageLoaded = Date.now();
  setInterval(() => {
    if (!$("whisper-banner").classList.contains("hidden") || Date.now() - pageLoaded < 10000) {
      refreshHealth();
    }
  }, 1000);
  $("whisper-retry-btn").addEventListener("click", async () => {
    $("whisper-retry-btn").disabled = true;
    try {
      const pending = api("/api/whisper/preload", { method: "POST" });
      setTimeout(refreshHealth, 500);
      await pending;
    } catch (err) {
      console.error("Speech model retry failed:", err);
    } finally {
      $("whisper-retry-btn").disabled = false;
      refreshHealth();
    }
  });
}

init();
