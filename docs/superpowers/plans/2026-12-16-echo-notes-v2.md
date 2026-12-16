# Echo Notes v2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Better mixed-language transcription, remembered speakers, export and sharing, translation, and local or CLI AI, published as a public repo.

**Architecture:** Keep the FastAPI + plain JS app. Recording writes one time-aligned WAV per channel and shows rough live text; a background job then diarizes and re-transcribes those files and replaces the rough transcript. LLM work goes through one `Engine` interface.

**Tech Stack:** Python 3.14, FastAPI, faster-whisper (`large-v3-turbo`), sherpa-onnx 2.0.4, PyAV, OpenCC, python-docx, fpdf2, pytest.

**Spec:** `docs/superpowers/specs/2026-12-16-echo-notes-v2-design.md`

## Global Constraints

- Windows only. Run tests with `.venv\Scripts\python.exe -m pytest -q`.
- Tests never load real models, open audio devices, play sound, or reach the network. Fake them.
- Existing meeting files must keep opening.
- Nothing leaves the PC except by an explicit user action; never fall back from the local engine to a CLI engine.
- Never put transcript text or prompts on a command line that passes through `cmd`; use stdin or a file.
- No personal paths, names or emails in committed files. Machine settings live in `config.json` (ignored).
- Sidecar data lives in `<notes_dir>/.echo/`, audio in `<notes_dir>/audio/`, voices in `<notes_dir>/speakers.json`.
- Commit after each task.

## Review Focus

1. System audio silent for minutes (loopback sends no packets): saved audio stays aligned with timestamps. (Task 1)
2. A long or mostly Chinese meeting: every prompt fits a 16k context. (Task 5)
3. A meeting edited or deleted while its redo runs: edits survive, deleted stays deleted. (Task 4)
4. A one-second or silent recording: the redo never replaces text with nothing. (Task 4)
5. A Chinese meeting title: export produces a valid filename and download header. (Task 6)

---

### Task 0: Repository and dependencies (coordinator)

- [x] `.gitignore`: `.venv/`, `__pycache__/`, `.pytest_cache/`, `config.json`, `*.log`, `*.wav`, `audio/`, `.echo/`, `speakers.json`, `models/`.
- [x] `git init -b main`, repo-local `user.email` set to the GitHub no-reply address, baseline commit of the existing code and docs.
- [x] Add `sherpa-onnx==2.0.4`, `opencc-python-reimplemented`, `python-docx`, `fpdf2` to `requirements.txt`; `pytest` to `requirements-dev.txt`; install.
- [x] `scripts/download_models.py`: fetches into `models/` (skip if present) `sherpa-onnx-pyannote-segmentation-3-0.tar.bz2` (release `speaker-segmentation-models`) and `3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx` (release `speaker-recongition-models`) from `k2-fsa/sherpa-onnx`, and `large-v3-turbo` through `faster_whisper.download_model`.

### Task 1: Audio capture

**Files:** Modify `backend/audio_capture.py`; test `tests/test_audio.py`.

**Interfaces — Produces:**
- `AlignedWavWriter(path: Path)` with `write(samples_16k: np.ndarray, elapsed: float)` and `close()`. `elapsed` is meeting seconds at the end of the packet.
- `DualAudioCapture(..., audio_paths: dict[str, Path] | None)` replaces `wav_output_path`; keys `"system"`, `"mic"`.
- `StreamResampler(channels: int, sample_rate: int).push(pcm: bytes) -> np.ndarray`, one per stream, keeping filter state (PyAV `AudioResampler`).

- [x] Tests: `test_writer_pads_gap` (1 s at elapsed 1.0, then 1 s at elapsed 10.0 gives a 10 s file, ±0.1 s, zeros between); `test_resampler_is_continuous` (a 440 Hz 48 kHz sine pushed in 100 ms packets matches the one-shot result, max abs difference < 0.01); `test_long_speech_cuts_at_quiet_point` (speech past `max_chunk_duration` with a 0.2 s dip 2 s before the limit is cut inside the dip, and the remainder starts the next chunk); `test_preroll_cleared_after_flush`.
- [x] Run, see them fail; implement; run, see them pass; commit.

The quiet-point cut searches the last 4 s for the lowest-RMS 100 ms frame.

### Task 2: Transcriber

**Files:** Modify `backend/transcriber.py`, `backend/config.py`; test `tests/test_transcriber.py`.

**Interfaces — Produces:**
- `TranscriptSegment` gains `lang: str = ""` (in `backend/storage.py`).
- `pick_language(probs: list[tuple[str, float]], allowed: list[str]) -> str`
- `to_script(text: str, lang: str, script: str) -> str` (`"traditional"` uses OpenCC `s2tw`, `"simplified"` uses `tw2s`; only when `lang == "zh"`)
- `WhisperTranscriber.transcribe_block(audio_16k, *, allowed: list[str], script: str, model_name: str, device_pref: str, prompt: str = "", accurate: bool = False) -> tuple[str, str]` returning `(text, lang)`. `transcribe_chunk` and file import use it.
- Settings: `whisper_model="large-v3-turbo"`, `spoken_languages=["en","tl","zh"]`, `chinese_script="traditional"`, `config_version=2`. A config without `config_version` has `whisper_model` upgraded and `ollama_*` dropped.

Decoding: task `transcribe` (never translate), language from `detect_language` restricted by `pick_language`, temperature `[0.0, 0.2, 0.4, 0.6]`, `compression_ratio_threshold=2.4`, `condition_on_previous_text=False`; `accurate` uses beam 5, live beam 2. `prompt` is passed only when it is in the same language as the block.

- [x] Tests: `test_pick_language_ignores_disallowed` (`[("ms",.6),("tl",.3),("en",.1)]`, allowed en/tl/zh, gives `tl`); `test_to_script` (`这个软件` in traditional gives `這個軟件`; English and `ja` text unchanged); `test_transcribe_block_never_translates` (fake model records `task="transcribe"` and the fallback temperatures); `test_old_config_upgrades`.
- [x] Run, fail, implement, pass, commit.

### Task 3: Speakers

**Files:** Create `backend/speakers.py`; test `tests/test_speakers.py`.

**Interfaces — Produces:**
- `Turn(start: float, end: float, cluster: int)`
- `diarize(audio_16k) -> list[Turn]` and `embed(audio_16k) -> list[float]` in `SherpaSpeakers(models_dir)`; both on CPU.
- `merge_turns(turns, max_gap=1.0, max_len=28.0) -> list[Turn]`
- `cluster_embeddings(audio, turns, embed) -> dict[int, list[float]]` (turns of 1.5 s or more, up to 60 s per cluster, mean of normalized vectors)
- `VoiceStore(path)`: `match(emb) -> tuple[str | None, float]`, `remember(name, emb, is_me=False)` (keeps last 10), `me() -> str | None`, `list() -> list[dict]`, `rename(id, name)`, `forget(id)`.
- `assign_labels(channel: str, clusters: dict, store: VoiceStore, start_index: int) -> dict[int, Label]`, `Label(name: str, suggestion: str | None)`. Cosine ≥ 0.6 applies the name; 0.45–0.6 keeps `Speaker N` and suggests. Mic channel: one unmatched cluster is `store.me() or "You"`; several unmatched clusters with no `is_me` match are all `Speaker N`. No name is applied to two clusters of one channel.

- [x] Tests: one per threshold band, the two mic rules, no-duplicate-name, `test_store_roundtrip_and_forget`, `test_merge_turns` (gap and length limits, different clusters never merged). Use made-up 4-dimension vectors.
- [x] Run, fail, implement, pass, commit.

### Task 4: Accurate pass and speaker naming

**Files:** Create `backend/redo.py`, `frontend/speakers.js`; modify `backend/storage.py`, `backend/main.py`, `frontend/app.js`, `frontend/index.html`, `frontend/styles.css`; test `tests/test_redo.py`, `tests/test_storage.py`.

**Interfaces — Consumes:** Tasks 1–3. **Produces:**
- Transcript line: `- **[00:00:11] Ana:** text <!-- src:mic lang:tl -->`. Lines without the comment parse as before. Names are stripped of `* : < >` and newlines.
- `Sidecar(notes_dir, meeting_id)`: `load() -> dict`, `save(dict)`, `delete()`; keys `redo` (`{"state": "pending"|"failed"|"done", "error": str}`), `voices` (`{label: embedding}`), `suggestions`, `translations`.
- `run_redo(meeting_id, storage, transcriber, speakers, store, settings, progress: Callable[[str, float], None])`
- `RedoQueue`: one worker thread; `add(meeting_id)`, `resume_pending()` at startup.
- `POST /api/meetings/{id}/redo`; `POST /api/meetings/{id}/speakers` body `{"label","name","is_me"}`; `GET /api/speakers`, `PUT|DELETE /api/speakers/{sid}`; websocket message `{"type":"redo","meeting_id","stage","progress"}`.

Stop saves the rough transcript and returns at once, then queues the redo. The redo re-reads the meeting just before saving and replaces only `transcript`; if the meeting is gone it writes nothing; if the result is empty it keeps the rough text and marks `done`. On success audio is deleted unless `save_audio` ("Keep audio") is on; on failure audio stays. Delete meeting also removes audio and sidecar. Auto-summary runs when the redo finishes. Imported files go through the same pass with channel `file`.

UI: progress banner and Retry on failure; speaker labels are clickable (name, "This is me", accept suggestion) and disabled while the redo is pending; a Speakers screen in Settings renames and forgets; Settings shows that headphones are expected, and has language and Chinese-script choices.

- [x] Tests: `test_src_survives_rename`, `test_old_transcript_lines_still_parse`, `test_redo_keeps_title_and_notes_edited_meanwhile`, `test_redo_on_deleted_meeting_writes_nothing`, `test_empty_result_keeps_rough_text`, `test_failed_redo_keeps_audio`, `test_naming_a_label_teaches_voice`, `test_pending_redo_resumes`.
- [x] Run, fail, implement, pass, commit.

### Checkpoint (owner)

- [ ] Owner records about 2 minutes mixing English, Tagalog and Mandarin with two voices and "Keep audio" on, compares rough and redone text, and names a speaker; then a second recording to confirm recognition. Stop here until they judge it. Any other model download needs their approval.

### Task 5: AI engines, lifecycle, request safety

**Files:** Create `backend/llm.py`, `backend/llm_server.py`, `backend/security.py`; modify `backend/summarizer.py`, `backend/main.py`, `launch.py`, `frontend/`; test `tests/test_llm.py`, `tests/test_summarizer.py`, `tests/test_security.py`.

**Interfaces — Produces:**
- `Engine`: `id: str`, `label: str`, `company: str | None`, `warning: str | None`, `available() -> bool`, `async stream(system: str, prompt: str) -> AsyncIterator[str]`
- `engines(settings) -> dict[str, Engine]` with ids `local`, `claude`, `cursor`, `grok`, `antigravity`
- `estimate_tokens(text) -> int` (CJK characters count 1 each, others 1 per 3.5)
- `LlamaServer(command: str, url: str)`: `ensure()`, `stop()`; `stop()` only kills what `ensure()` started, tree and all (Windows job object with kill-on-close).
- Settings: `ai_engine="local"`, `llm_url="http://127.0.0.1:8080/v1"`, `llm_model="qwen4-35b-a3b"`, `llm_server_command=""` (`.cmd`/`.bat` run through `cmd /c`)
- `GET /api/engines`

Local engine: `/chat/completions` streaming, `chat_template_kwargs={"enable_thinking": false}`, drop `<think>` blocks. CLI engines: empty temporary working folder, 10 minute timeout, output streamed; flags per tool verified against its `--help`: Claude `-p --tools "" --strict-mcp-config --safe-mode --no-session-persistence`, Grok `--prompt-file`, empty `--tools`, web off; Cursor `-p --mode ask`; Antigravity plan mode with a deny-all `--settings`. A tool that cannot be held to read-only is left out. Cursor and Antigravity set `warning`: "A line in a transcript could trick this tool into reading a file on your PC and sending it to <company>."

Summarizer takes an `Engine`; any input over 9000 estimated tokens is summarized in parts; Ask on a long meeting sends the notes plus the parts that best match the question's words, within the same budget. Ollama code is removed.

Lifecycle: the local server starts at app start and before the redo nothing is restarted; measure graphics memory with `nvidia-smi` with both loaded and adjust the owner's local command if under 2.5 GB is free for speech. When no page has been connected for 10 s (30 s while recording), after at least one had been, stop and save any recording (redo stays pending), stop the started server, exit. The page warns before closing while recording.

Security: CORS middleware removed; reject HTTP and websocket requests whose `Host` is not `127.0.0.1:<port>`/`localhost:<port>` or whose `Origin` is present and differs.

- [ ] Tests: `test_foreign_origin_rejected`, `test_foreign_host_rejected`, `test_websocket_origin_rejected`; `test_long_chinese_meeting_stays_in_budget` (60k Chinese characters: every prompt sent to a fake engine is under 12000 estimated tokens); `test_cli_prompt_not_in_argv` (every CLI engine); `test_thinking_removed`; `test_stop_leaves_foreign_server`; `test_idle_shutdown_needs_a_prior_client`.
- [ ] Run, fail, implement, pass; run one real short prompt through each installed engine with made-up text; commit.

### Task 6: Downloads and sharing

**Files:** Create `backend/export.py`, `backend/share.py`, `frontend/share.js`; modify `backend/main.py`, `frontend/`; test `tests/test_export.py`, `tests/test_share.py`.

**Interfaces — Produces:**
- `build_export(meeting, content: "notes"|"transcript"|"both", fmt: "txt"|"md"|"docx"|"pdf"|"srt", translation: dict | None, lang_mode: "original"|"translation"|"both") -> tuple[bytes, str]` (data, filename). SRT is transcript only.
- `GET /api/meetings/{id}/export`; `POST /api/meetings/{id}/share/discord`; `POST|GET /api/meetings/{id}/share/gist`, `DELETE /api/shares/{gist_id}`.

Word and PDF use Microsoft JhengHei from `C:\Windows\Fonts` with a Latin fallback. Discord: only `https://discord.com/api/webhooks/…` or `discordapp.com`, `allowed_mentions={"parse": []}`, over 1900 characters goes as an attached `.md`. Gist: `gh gist create` without `--public`, content on stdin; unavailable without a signed-in `gh`. Email: `mailto:` draft, over 1800 characters copies to the clipboard and says to paste. Copy formatted writes `text/html` and `text/plain`. Discord and Gist show a preview and ask first; default content is notes.

- [ ] Tests: every format opens and contains `ñ` and `中文`; `test_chinese_title_filename_and_header`; `test_srt_times`; `test_discord_rejects_other_hosts`; `test_discord_no_mentions_and_long_attachment`; `test_gist_is_secret`.
- [ ] Run, fail, implement, pass, commit.

### Task 7: Translation

**Files:** Create `backend/translate.py`; modify `backend/main.py`, `frontend/`; test `tests/test_translate.py`.

**Interfaces — Produces:**
- `translate_texts(items: list[tuple[str, str]], target: str, api_key: str = "", client=None) -> list[str]`, items `(text, source_lang)`; raises `TranslateError` (carrying `done: list[str]`)
- `LANGUAGES: dict[str, str]` (Google codes, including `zh-TW`, `zh-CN`, `tl`)
- `POST /api/meetings/{id}/translate` body `{"target"}`; results stored in the sidecar under `translations[target]`, keyed by SHA-1 of the source line
- Setting `google_api_key=""`

With a key: `translation.googleapis.com/language/translate/v2`, key in the `X-goog-api-key` header, at most 128 lines and 5000 characters per request. Without: POST to `translate.googleapis.com/translate_a/single?client=gtx`, lines batched per source language up to 4000 characters joined by newlines, unknown language one per request, short pause between requests; a line-count mismatch retries that batch line by line. Never switch routes on failure. The Translate control says the text goes to Google.

- [ ] Tests: `test_order_kept_across_language_batches`, `test_mismatch_falls_back_to_lines`, `test_key_in_header_not_url`, `test_failure_keeps_finished_lines`, `test_redo_text_change_invalidates_translation`.
- [ ] Run, fail, implement, pass; translate two made-up lines for real once; commit.

### Task 8: README, license, publish (coordinator)

- [ ] README: setup, `scripts/download_models.py`, local engine setup, CLI engines and their warnings, headphones, what leaves the PC.
- [ ] `LICENSE`: MIT, `Copyright (c) 2026 EntropicEquanimity`.
- [ ] Verify the spec's "Done when" list in the running app.
- [ ] Scan tracked files and history for personal paths, names, emails and keys; then `gh repo create echo-notes --public --source . --push`.
