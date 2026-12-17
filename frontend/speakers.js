/* The accurate-pass banner, speaker naming, saved voices and spoken languages.
   Loaded before app.js; uses its helpers ($, state, api, showToast) at run time only. */

const redoProgress = {}; // meeting id -> last "redo" websocket message
const AUTO_SUMMARY_KEY = "echo_auto_summarize"; // survives a reload or restart during the pass
let namingTarget = null; // {meetingId, label}

const LANGUAGE_CHOICES = {
  en: "English",
  tl: "Tagalog",
  zh: "Chinese",
  es: "Spanish",
  fr: "French",
  de: "German",
  ja: "Japanese",
  ko: "Korean",
};

// --- Auto-summary, once the accurate pass is done ---
function queuedSummaries() {
  try {
    return JSON.parse(localStorage.getItem(AUTO_SUMMARY_KEY)) || {};
  } catch {
    return {};
  }
}

function queueAutoSummary(meetingId, opts) {
  localStorage.setItem(AUTO_SUMMARY_KEY, JSON.stringify({ ...queuedSummaries(), [meetingId]: opts }));
}

function unqueueAutoSummary(meetingId) {
  const queued = queuedSummaries();
  const opts = queued[meetingId];
  delete queued[meetingId];
  localStorage.setItem(AUTO_SUMMARY_KEY, JSON.stringify(queued));
  return opts;
}

async function runQueuedSummary(meetingId) {
  if (!queuedSummaries()[meetingId]) return;
  let meeting;
  try {
    meeting = await api(`/api/meetings/${meetingId}`);
  } catch (err) {
    if (err.message === "Meeting not found.") unqueueAutoSummary(meetingId);
    return;
  }
  // Still pending, or failed and waiting for a retry
  if (meeting.redo?.state !== "done") return;
  const opts = unqueueAutoSummary(meetingId); // whoever takes the entry runs it
  if (!opts || !state.settings?.auto_summarize) return;
  if (meeting.transcript.length > 0 || meeting.jottings.trim()) {
    await runSummarize(meetingId, opts);
  }
}

// --- Accurate-pass progress ---
function renderRedoBanner() {
  const m = state.selectedMeeting;
  const banner = $("redo-banner");
  const status = m?.redo?.state;
  const failed = status === "failed";

  $("save-audio-btn").classList.toggle("hidden", !m?.has_audio);
  $("redo-speakers-btn").classList.toggle("hidden", !m?.has_audio || status === "pending");
  banner.classList.toggle("hidden", status !== "pending" && !failed);
  banner.classList.toggle("warning-banner", failed);
  banner.classList.toggle("info-banner", !failed);
  $("redo-banner-spinner").classList.toggle("hidden", failed);
  $("redo-retry-btn").classList.toggle("hidden", !(failed && m.has_audio));

  if (failed) {
    $("redo-banner-text").textContent =
      `The accurate pass failed: ${m.redo.error || "unknown error"}. What was saved is unchanged.`;
  } else if (status === "pending") {
    const msg = redoProgress[m.id];
    const labels = {
      speakers: "Telling speakers apart (takes several minutes for a long call)",
      transcribing: "Transcribing again, carefully",
    };
    const label = labels[msg?.stage];
    $("redo-banner-text").textContent = label
      ? `${label}... ${Math.round((msg.progress || 0) * 100)}%`
      : "Waiting for the accurate pass...";
  }
}

async function refreshAfterRedo(meetingId) {
  if (state.selectedMeeting?.id !== meetingId) return;
  try {
    const fresh = await api(`/api/meetings/${meetingId}`);
    if (state.selectedMeeting?.id !== meetingId) return;
    // Only what the pass changes, so notes being edited and the chat are left alone
    Object.assign(state.selectedMeeting, {
      transcript: fresh.transcript,
      redo: fresh.redo,
      suggestions: fresh.suggestions,
      translations: fresh.translations,
      has_audio: fresh.has_audio,
      audio_channels: fresh.audio_channels,
      people: fresh.people,
    });
    $("detail-seg-badge").textContent = String(fresh.transcript.length);
    renderRedoBanner();
    renderDetailTranscript();
  } catch (err) {
    console.error(err);
  }
}

function redoFinished(msg) {
  return msg?.stage === "done" || msg?.stage === "failed";
}

async function handleRedoMessage(msg) {
  redoProgress[msg.meeting_id] = msg;
  if (!redoFinished(msg)) {
    const m = state.selectedMeeting;
    if (m?.id !== msg.meeting_id) return;
    if (m.redo?.state !== "pending") {
      m.redo = { state: "pending", error: "" };
      renderDetailTranscript();
    }
    renderRedoBanner();
    return;
  }
  await refreshAfterRedo(msg.meeting_id);
  await loadMeetings($("search-input").value);
  if (msg.stage === "done") await runQueuedSummary(msg.meeting_id);
}

function openPeopleDialog() {
  const m = state.selectedMeeting;
  if (!m) return;
  const channels = m.audio_channels || [];
  const imported = channels.includes("file");
  $("people-others-label").textContent = imported
    ? "People in the recording"
    : "Other people on the call";
  $("people-others").value = m.people?.system || m.people?.file || "";
  $("people-mic").value = m.people?.mic || 1;
  $("people-mic-field").classList.toggle("hidden", !channels.includes("mic"));
  $("people-modal").classList.remove("hidden");
}

function redoWithCount() {
  const number = (id) => Number.parseInt($(id).value, 10) || null;
  const body = { others: number("people-others"), at_mic: number("people-mic") };
  $("people-modal").classList.add("hidden");
  retryRedo(body);
}

async function retryRedo(people) {
  const m = state.selectedMeeting;
  if (!m) return;
  delete redoProgress[m.id];
  if (state.settings?.auto_summarize && !m.notes) queueAutoSummary(m.id, { auto_title: false });
  try {
    const options = { method: "POST" };
    if (people) {
      options.headers = { "Content-Type": "application/json" };
      options.body = JSON.stringify(people);
    }
    const fresh = await api(`/api/meetings/${m.id}/redo`, options);
    if (state.selectedMeeting?.id !== m.id) return;
    state.selectedMeeting.redo = fresh.redo;
    renderRedoBanner();
    renderDetailTranscript();
    if (redoFinished(redoProgress[m.id])) await refreshAfterRedo(m.id);
  } catch (err) {
    showToast(err.message, "error");
  }
}

// --- Naming a speaker ---
async function openSpeakerDialog(label) {
  const m = state.selectedMeeting;
  if (!m) return;
  namingTarget = { meetingId: m.id, label };
  const suggestion = m.suggestions?.[label];

  $("speaker-current").textContent = label;
  $("speaker-name-input").value = /^(Speaker \d+|You|System Audio|Audio)$/.test(label) ? "" : label;
  $("speaker-is-me").checked = false;
  $("speaker-suggestion-btn").classList.toggle("hidden", !suggestion);
  $("speaker-suggestion-btn").textContent = suggestion ? `Yes, this is ${suggestion}` : "";
  $("speaker-suggestion-btn").dataset.name = suggestion || "";
  $("speaker-modal").classList.remove("hidden");
  $("speaker-name-input").focus();

  try {
    const known = await api("/api/speakers");
    const options = $("known-speakers");
    options.innerHTML = "";
    for (const person of known) {
      const opt = document.createElement("option");
      opt.value = person.name;
      options.appendChild(opt);
    }
  } catch (err) {
    console.error(err);
  }
}

function closeSpeakerDialog() {
  $("speaker-modal").classList.add("hidden");
  namingTarget = null;
}

async function saveSpeakerName(name, isMe) {
  if (!namingTarget) return;
  if (!name && !isMe) {
    showToast("Enter a name.", "error");
    return;
  }
  const { meetingId, label } = namingTarget;
  try {
    const saved = await api(`/api/meetings/${meetingId}/speakers`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label, name, is_me: isMe }),
    });
    closeSpeakerDialog();
    if (state.selectedMeeting?.id === meetingId) {
      state.selectedMeeting.transcript = saved.transcript;
      state.selectedMeeting.suggestions = saved.suggestions;
      state.selectedMeeting.translations = saved.translations;
      renderDetailTranscript();
    }
    await loadMeetings($("search-input").value);
  } catch (err) {
    showToast(err.message, "error");
  }
}

// --- Saved voices (Settings) ---
async function loadSpeakerList() {
  try {
    renderSpeakerList(await api("/api/speakers"));
  } catch (err) {
    showToast(err.message, "error");
  }
}

function renderSpeakerList(people) {
  const list = $("speakers-list");
  list.innerHTML = "";
  if (!people.length) {
    list.innerHTML = `<small class="muted-text">Nobody yet. Click a speaker label in a transcript to name them.</small>`;
    return;
  }
  for (const person of people) {
    const row = document.createElement("div");
    row.className = "speaker-row";
    row.innerHTML = `
      <input type="text" class="input-sm" value="${escapeHtml(person.name)}" aria-label="Speaker name" />
      <span class="muted-text">${person.is_me ? "You &middot; " : ""}${Number(person.samples)} voice sample(s)</span>
      <button type="button" class="btn btn-secondary btn-sm">Rename</button>
      <button type="button" class="btn btn-ghost btn-sm btn-text-danger">Forget</button>
    `;
    const input = row.querySelector("input");
    const [renameBtn, forgetBtn] = row.querySelectorAll("button");
    renameBtn.addEventListener("click", async () => {
      try {
        renderSpeakerList(
          await api(`/api/speakers/${encodeURIComponent(person.id)}`, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name: input.value }),
          })
        );
        showToast("Speaker renamed.", "success");
      } catch (err) {
        showToast(err.message, "error");
      }
    });
    forgetBtn.addEventListener("click", async () => {
      if (!confirm(`Forget the voice of "${person.name}"? Past transcripts keep the name.`)) return;
      try {
        await api(`/api/speakers/${encodeURIComponent(person.id)}`, { method: "DELETE" });
        await loadSpeakerList();
      } catch (err) {
        showToast(err.message, "error");
      }
    });
    list.appendChild(row);
  }
}

// --- Spoken languages (Settings) ---
function renderSpokenLanguages(selected) {
  const box = $("set-spoken-languages");
  box.innerHTML = "";
  const codes = [...new Set([...Object.keys(LANGUAGE_CHOICES), ...selected])];
  for (const code of codes) {
    const label = document.createElement("label");
    label.className = "checkbox-field";
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = code;
    input.checked = selected.includes(code);
    const text = document.createElement("span");
    text.textContent = LANGUAGE_CHOICES[code] || code;
    label.append(input, text);
    box.appendChild(label);
  }
}

function selectedSpokenLanguages() {
  return [...$("set-spoken-languages").querySelectorAll("input:checked")].map((el) => el.value);
}

function bindSpeakerEvents() {
  $("redo-retry-btn").addEventListener("click", () => retryRedo());
  $("redo-speakers-btn").addEventListener("click", openPeopleDialog);
  $("people-go-btn").addEventListener("click", redoWithCount);
  for (const id of ["close-people-btn", "cancel-people-btn"]) {
    $(id).addEventListener("click", () => $("people-modal").classList.add("hidden"));
  }
  $("detail-transcript-feed").addEventListener("click", (e) => {
    const btn = e.target.closest(".speaker-btn");
    if (btn && !btn.disabled) openSpeakerDialog(btn.dataset.speaker);
  });
  $("speaker-form").addEventListener("submit", (e) => {
    e.preventDefault();
    saveSpeakerName($("speaker-name-input").value.trim(), $("speaker-is-me").checked);
  });
  $("speaker-suggestion-btn").addEventListener("click", (e) => {
    saveSpeakerName(e.currentTarget.dataset.name, $("speaker-is-me").checked);
  });
  $("close-speaker-btn").addEventListener("click", closeSpeakerDialog);
  $("cancel-speaker-btn").addEventListener("click", closeSpeakerDialog);
}
