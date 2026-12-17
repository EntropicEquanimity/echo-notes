/* Downloads, sharing and translation.
   Loaded before app.js; uses its helpers ($, state, api, showToast, renderMarkdown) at run time only.
   Titles, transcripts and translations only ever reach the page as text, never as HTML. */

const MAILTO_LIMIT = 1800; // longer draft links are not reliably opened on Windows

let languages = {}; // translation targets: code -> name
const translationView = { meetingId: null, target: "" }; // what the transcript tab shows
let translatingId = null; // meeting being translated
let shareSession = null; // the open Share dialog: {meetingId, github, discord, pending}

// --- Translation ---
async function loadLanguages() {
  try {
    languages = await api("/api/languages");
  } catch (err) {
    console.error(err);
    return;
  }
  const select = $("translate-target");
  for (const [code, name] of Object.entries(languages)) {
    select.appendChild(new Option(name, code));
  }
  if (state.selectedMeeting) renderDetailTranscript();
}

function renderTranslateBar() {
  const m = state.selectedMeeting;
  if (!m) return;
  if (translationView.meetingId !== m.id) {
    translationView.meetingId = m.id;
    translationView.target = Object.keys(m.translations || {})[0] || "";
  }
  const target = translationView.target;
  const done = Object.keys(m.translations?.[target] || {}).length;
  const missing = m.transcript.length - done;
  const busy = translatingId === m.id;

  $("translate-target").value = target;
  $("translate-btn").textContent = busy ? "Translating..." : "Translate";
  $("translate-btn").disabled =
    !target || !!translatingId || m.redo?.state === "pending" || missing <= 0;
  $("translate-status").textContent =
    !target || !m.transcript.length || busy
      ? ""
      : !done
        ? "Not translated yet."
        : missing > 0
          ? `${missing} line(s) not translated yet.`
          : "All lines translated.";
}

// The translated line goes under the original, which stays as it was
function appendTranslation(row, seg) {
  const text = state.selectedMeeting?.translations?.[translationView.target]?.[seg.id];
  if (!text || text === seg.text) return;
  const line = document.createElement("div");
  line.className = "segment-translation";
  line.lang = translationView.target;
  line.textContent = text;
  row.appendChild(line);
}

async function translateMeeting() {
  const m = state.selectedMeeting;
  const target = translationView.target;
  if (!m || !target || translatingId) return;
  translatingId = m.id;
  renderTranslateBar();

  const show = (fresh) => {
    if (state.selectedMeeting?.id !== m.id) return;
    state.selectedMeeting.transcript = fresh.transcript;
    state.selectedMeeting.translations = fresh.translations;
  };
  try {
    show(
      await api(`/api/meetings/${m.id}/translate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ target }),
      })
    );
    showToast("Transcript translated.", "success");
  } catch (err) {
    showToast(err.message, "error");
    try {
      show(await api(`/api/meetings/${m.id}`)); // the lines that did finish
    } catch (reloadError) {
      console.error(reloadError);
    }
  } finally {
    translatingId = null;
    renderDetailTranscript();
  }
}

// --- What to include ---
// Each option's value is "mode|language code"
function fillLanguageSelect(select, meeting) {
  select.innerHTML = "";
  select.appendChild(new Option("Original only", "original|"));
  for (const code of Object.keys(meeting.translations || {})) {
    const name = languages[code] || code;
    select.appendChild(new Option(`${name} translation only`, `translation|${code}`));
    select.appendChild(new Option(`Original and ${name}`, `both|${code}`));
  }
}

function includeParams(contentSelect, languageSelect) {
  const content = contentSelect.value;
  const [mode, lang] =
    content === "notes" ? ["original", ""] : (languageSelect.value || "original|").split("|");
  return { content, mode, lang };
}

function showLanguageField(field, meeting, content) {
  const translated = Object.keys(meeting?.translations || {}).length > 0;
  field.classList.toggle("hidden", content === "notes" || !translated);
}

// --- Download ---
function openDownloadDialog(content) {
  const m = state.selectedMeeting;
  if (!m) return;
  $("download-content").value = content || (m.notes ? "notes" : "transcript");
  if ($("download-format").value === "srt") $("download-format").value = "docx";
  fillLanguageSelect($("download-language"), m);
  syncDownloadDialog();
  $("download-modal").classList.remove("hidden");
}

function syncDownloadDialog() {
  const subtitles = $("download-format").value === "srt";
  const content = $("download-content");
  if (subtitles) content.value = "transcript";
  content.disabled = subtitles; // subtitles are the transcript
  showLanguageField($("download-language-field"), state.selectedMeeting, content.value);
}

async function saveAudio() {
  const m = state.selectedMeeting;
  if (!m) return;
  const button = $("save-audio-btn");
  button.disabled = true;
  showToast("Preparing the audio...");
  try {
    const res = await fetch(`/api/meetings/${m.id}/audio`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    saveResponse(res.headers, await res.blob(), "meeting.mp3");
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    button.disabled = false;
  }
}

/** Hand a fetched file to the browser as a download, under the name the app gave it. */
function saveResponse(headers, blob, fallback) {
  const match = (headers.get("Content-Disposition") || "").match(/filename\*=UTF-8''([^;]+)/);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = match ? decodeURIComponent(match[1]) : fallback;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(link.href), 30000);
}

async function downloadExport() {
  const m = state.selectedMeeting;
  if (!m) return;
  const params = new URLSearchParams({
    fmt: $("download-format").value,
    ...includeParams($("download-content"), $("download-language")),
  });
  $("download-go-btn").disabled = true;
  try {
    const res = await fetch(`/api/meetings/${m.id}/export?${params}`);
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    saveResponse(res.headers, await res.blob(), "meeting");
    $("download-modal").classList.add("hidden");
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    $("download-go-btn").disabled = false;
  }
}

// --- Share ---
async function openShareDialog() {
  const m = state.selectedMeeting;
  if (!m) return;
  const session = { meetingId: m.id, github: null, discord: null, pending: null };
  shareSession = session;
  $("share-content").value = "notes";
  fillLanguageSelect($("share-language"), m);
  $("share-links").innerHTML = "";
  showShareChoices();
  $("share-modal").classList.remove("hidden");
  await loadShareStatus();
}

function closeShareDialog() {
  $("share-modal").classList.add("hidden");
  shareSession = null;
}

async function loadShareStatus() {
  const session = shareSession;
  if (!session) return;
  try {
    const status = await api(`/api/meetings/${session.meetingId}/share/gist`);
    if (shareSession !== session) return;
    session.github = status.github;
    session.discord = status.discord;
    renderShareLinks(status.links);
  } catch (err) {
    if (shareSession !== session) return;
    session.github = session.discord = { available: false, reason: err.message };
  }
  renderShareButtons();
}

function renderShareButtons() {
  for (const [service, status] of [
    ["discord", shareSession?.discord],
    ["github", shareSession?.github],
  ]) {
    $(`share-${service}-btn`).disabled = !status?.available;
    $(`share-${service}-reason`).textContent = !status ? "Checking..." : status.reason;
  }
}

// Back to the four choices; whatever was about to be sent is dropped
function showShareChoices() {
  if (!shareSession) return;
  shareSession.pending = null;
  $("share-choices").classList.remove("hidden");
  $("share-confirm").classList.add("hidden");
  $("share-send-btn").classList.add("hidden");
  $("share-back-btn").classList.add("hidden");
  showLanguageField($("share-language-field"), state.selectedMeeting, $("share-content").value);
  renderShareButtons();
}

async function sharePreview() {
  const params = includeParams($("share-content"), $("share-language"));
  const preview = await api(
    `/api/meetings/${shareSession.meetingId}/share/preview?${new URLSearchParams(params)}`
  );
  return { preview, params };
}

// Clipboard with both a formatted and a plain version, so either kind of editor can paste it
async function copyPreview(preview) {
  const box = document.createElement("div");
  box.innerHTML = renderMarkdown(preview.markdown); // escapes all of it
  box.querySelectorAll('input[type="checkbox"]').forEach((input) => {
    input.replaceWith(input.hasAttribute("checked") ? "☑ " : "☐ ");
  });
  await navigator.clipboard.write([
    new ClipboardItem({
      "text/html": new Blob([box.innerHTML], { type: "text/html" }),
      "text/plain": new Blob([preview.text], { type: "text/plain" }),
    }),
  ]);
}

async function copyFormatted() {
  try {
    const { preview } = await sharePreview();
    await copyPreview(preview);
    showToast("Copied. Paste it into an email or chat.", "success");
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function draftEmail() {
  try {
    const { preview } = await sharePreview();
    const subject = `mailto:?subject=${encodeURIComponent(preview.title)}`;
    let url = `${subject}&body=${encodeURIComponent(preview.text.replace(/\r?\n/g, "\r\n"))}`;
    if (url.length > MAILTO_LIMIT) {
      await copyPreview(preview);
      url = subject;
      showToast("Too long for a draft link: it is copied. Paste it into the email.", "success");
    }
    const link = document.createElement("a");
    link.href = url;
    link.click();
  } catch (err) {
    showToast(err.message, "error");
  }
}

function addPreviewBlock(label, text) {
  const caption = document.createElement("div");
  caption.className = "muted-text";
  caption.textContent = label;
  const block = document.createElement("pre");
  block.className = "share-preview";
  block.textContent = text;
  $("share-confirm-content").append(caption, block);
}

// Discord and GitHub: show exactly what would go, and send only on a second click
async function confirmShare(service) {
  const session = shareSession;
  try {
    const { preview, params } = await sharePreview();
    if (shareSession !== session) return;
    session.pending = { service, body: { ...params, digest: preview.digest } };
    const box = $("share-confirm-content");
    box.innerHTML = "";

    if (service === "discord") {
      $("share-confirm-title").textContent =
        "This will be posted to the Discord channel of your webhook:";
      addPreviewBlock("Message", preview.discord.message);
      if (preview.discord.attachment !== null) {
        addPreviewBlock("Attached file: notes.md", preview.discord.attachment);
      }
    } else {
      $("share-confirm-title").textContent =
        "This will be uploaded to GitHub as a secret gist. Anyone who has the link can read it.";
      addPreviewBlock("File name", preview.gist.filename);
      addPreviewBlock("Description", preview.gist.description);
      addPreviewBlock("Content", preview.markdown);
    }

    $("share-send-btn").textContent = service === "discord" ? "Send to Discord" : "Create link";
    $("share-send-btn").disabled = false;
    $("share-choices").classList.add("hidden");
    $("share-confirm").classList.remove("hidden");
    $("share-send-btn").classList.remove("hidden");
    $("share-back-btn").classList.remove("hidden");
  } catch (err) {
    showToast(err.message, "error");
  }
}

async function sendShare() {
  const session = shareSession;
  if (!session?.pending) return;
  const { service, body } = session.pending;
  $("share-send-btn").disabled = true;
  try {
    await api(`/api/meetings/${session.meetingId}/share/${service === "discord" ? "discord" : "gist"}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    showToast(service === "discord" ? "Sent to Discord." : "Private link created.", "success");
  } catch (err) {
    showToast(err.message, "error");
  }
  if (shareSession !== session) return;
  showShareChoices();
  await loadShareStatus();
}

function renderShareLinks(links) {
  const list = $("share-links");
  list.innerHTML = "";
  if (!links.length) {
    list.innerHTML = `<small class="muted-text">No links made from this meeting.</small>`;
    return;
  }
  for (const entry of links) {
    const row = document.createElement("div");
    row.className = "share-link-row";

    const link = document.createElement("a");
    link.textContent = entry.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    if (entry.url.startsWith("https://gist.github.com/")) link.href = entry.url;

    const made = document.createElement("span");
    made.className = "muted-text";
    made.textContent = formatDateLabel(entry.created_at);

    const copy = document.createElement("button");
    copy.type = "button";
    copy.className = "btn btn-secondary btn-sm";
    copy.textContent = "Copy";
    copy.addEventListener("click", async () => {
      await navigator.clipboard.writeText(entry.url);
      showToast("Link copied.", "success");
    });

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "btn btn-ghost btn-sm btn-text-danger";
    remove.textContent = "Delete";
    remove.addEventListener("click", async () => {
      if (!confirm("Delete this gist from GitHub? The link will stop working.")) return;
      remove.disabled = true;
      try {
        await api(`/api/shares/${encodeURIComponent(entry.gist_id)}`, { method: "DELETE" });
        showToast("Link deleted.");
        await loadShareStatus();
      } catch (err) {
        remove.disabled = false;
        showToast(err.message, "error");
      }
    });

    row.append(link, made, copy, remove);
    list.appendChild(row);
  }
}

function bindShareEvents() {
  $("translate-target").addEventListener("change", (e) => {
    translationView.target = e.target.value;
    renderDetailTranscript();
  });
  $("translate-btn").addEventListener("click", translateMeeting);

  $("save-audio-btn").addEventListener("click", saveAudio);
  $("download-btn").addEventListener("click", () => openDownloadDialog());
  $("download-transcript-btn").addEventListener("click", () => openDownloadDialog("transcript"));
  $("download-format").addEventListener("change", syncDownloadDialog);
  $("download-content").addEventListener("change", syncDownloadDialog);
  $("download-go-btn").addEventListener("click", downloadExport);
  for (const id of ["close-download-btn", "cancel-download-btn"]) {
    $(id).addEventListener("click", () => $("download-modal").classList.add("hidden"));
  }

  $("share-btn").addEventListener("click", openShareDialog);
  $("close-share-btn").addEventListener("click", closeShareDialog);
  // What was previewed no longer matches a changed choice
  $("share-content").addEventListener("change", showShareChoices);
  $("share-language").addEventListener("change", showShareChoices);
  $("share-email-btn").addEventListener("click", draftEmail);
  $("share-copy-btn").addEventListener("click", copyFormatted);
  $("share-discord-btn").addEventListener("click", () => confirmShare("discord"));
  $("share-github-btn").addEventListener("click", () => confirmShare("github"));
  $("share-back-btn").addEventListener("click", showShareChoices);
  $("share-send-btn").addEventListener("click", sendShare);

  loadLanguages();
}
