# One-click Windows Installer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A non-technical person downloads `EchoNotes-Setup.exe` from a GitHub release, double-clicks it, and gets a working Echo Notes with a Start-menu entry.

**Architecture:** `installer/build.ps1` builds a private Python 3.14 runtime (python.org embeddable zip plus `requirements.txt`), stages the app from git-tracked files only, scans the staging folder for secrets, and compiles it with Inno Setup into a per-user installer. The app gets one backend change: the Whisper model downloads on first launch with visible progress.

**Tech Stack:** PowerShell, Inno Setup 6, Python 3.14.2 embeddable amd64, `huggingface_hub` (already a faster-whisper dependency), pytest, the existing FastAPI backend and plain-JS frontend.

**Spec:** `docs/superpowers/specs/2026-12-18-one-click-installer-design.md`

## Global Constraints

- Work on branch `feat/installer`, open a PR, never push to main. Publish no GitHub release without the owner's yes.
- Python 3.14.2, `requirements.txt` as it is, sherpa-onnx 2.0.4.
- Install per user to `%LOCALAPPDATA%\Programs\EchoNotes`, no admin prompt (`PrivilegesRequired=lowest`). The app writes `config.json`, `speakers.json` and `models/` beside its code.
- Layout inside the install folder: `runtime\` (Python and `Lib\site-packages`) and `app\` (the repo files). `PROJECT_ROOT` is then `app\`.
- The installer never contains `config.json`, `speakers.json`, `*.wav`, `*.log`, a `.venv`, `evals\data`, the owner's models, a webhook URL, or a personal path.
- Never commit audio, the built `.exe`, or the build folder (`installer/build/` goes in `.gitignore`).
- Tests run with `PYTHONUTF8=1 .venv\Scripts\python.exe -m pytest -q`; baseline is 309 passed.
- Silent runs: nothing plays sound. Do not stop the llama-server on the GPU.
- Executors: the Antigravity quota may be spent; use Sonnet subagents for the code tasks, and Claude reviews, builds and commits.

## Review Focus

- A Windows user name with non-ASCII letters (the owner is in Taiwan), or a space, in the install path: runtime must start and import the app from `C:\Users\測試 user\AppData\Local\Programs\EchoNotes`.
- First launch with no internet: the app opens, says the speech model could not be downloaded, and a retry button works; no crash, no endless "Loading".
- Download interrupted halfway (PC sleeps, Wi-Fi drops): retry resumes or restarts cleanly with no corrupt half model loaded.
- Upgrade over a running Echo Notes: the installer closes it first, keeps `config.json`, `speakers.json` and `models\`, and does not touch meetings.
- Not enough disk space: the installer warns before copying (needs about 4 GB free: install plus the speech model).

---

### Task 1: Speaker-model download without Whisper

**Files:**
- Modify: `scripts/download_models.py`
- Test: `tests/test_download_models.py`

**Interfaces:**
- Consumes: the existing `fetch(url, dest)`, `main()`.
- Produces: `main(dest: Path | None = None, whisper: bool = True) -> None`, and CLI flags `--dest <dir>` and `--no-whisper`. The installer build calls `python scripts\download_models.py --dest <staging>\app\models --no-whisper`.

- [ ] **Step 1: Write the failing test** `test_no_whisper_skips_whisper_download` (monkeypatch `scripts.download_models.fetch` to create empty files and `tarfile.open` to a fake that creates `sherpa-onnx-pyannote-segmentation-3-0/model.onnx`; assert `main(dest=tmp_path, whisper=False)` creates the embedding file and the segmentation `model.onnx` under `tmp_path`, and that importing `faster_whisper.download_model` is never called) and `test_cli_flags_parse` (`parse_args(["--dest", "x", "--no-whisper"])` gives `dest=Path("x")`, `whisper=False`; no flags gives `dest=None`, `whisper=True`).
- [ ] **Step 2: Run** `pytest tests/test_download_models.py -q`. Expected: FAIL (`parse_args` and the `dest` parameter do not exist).
- [ ] **Step 3: Implement** `parse_args(argv: list[str] | None = None) -> argparse.Namespace` and the new `main` signature in `scripts/download_models.py`; `dest` replaces `MODELS_DIR` when given; the Whisper block runs only when `whisper` is true. Behaviour with no flags is unchanged.
- [ ] **Step 4: Run** the new tests and the full suite. Expected: all pass.
- [ ] **Step 5: Commit** `feat: download speaker models on their own for the installer`.

### Task 2: First-launch Whisper download with progress

**Files:**
- Create: `backend/model_download.py`
- Modify: `backend/transcriber.py` (call it from `ensure_loaded` before `WhisperModel(...)`, and add the download state to `status`), `frontend/app.js` and `frontend/index.html` and `frontend/styles.css` (a banner)
- Test: `tests/test_model_download.py`, extend `tests/test_transcriber*.py` if one exists

**Interfaces:**
- Produces in `backend/model_download.py`:
  - `class DownloadState` with fields `active: bool`, `done_bytes: int`, `total_bytes: int`, `error: str | None`, and `snapshot() -> dict` returning those four keys.
  - `is_cached(model_name: str) -> bool`: true when the Hugging Face cache already holds the model (use `faster_whisper.utils.download_model(model_name, local_files_only=True)` inside try/except).
  - `download(model_name: str, state: DownloadState) -> str`: downloads with `faster_whisper.utils.download_model(model_name, tqdm_class=<class that updates state>)`, returns the model folder path, sets `state.error` and re-raises on failure, always sets `active=False` at the end.
- `WhisperTranscriber.status` gains `"download": DownloadState.snapshot()`. `/api/health` already returns `status`, so the frontend reads `health.whisper.download`.
- `ensure_loaded` calls `download` when `is_cached` is false and passes the returned folder to `WhisperModel` instead of the name. When the model is cached, behaviour is unchanged.

- [ ] **Step 1: Write failing tests:**
  - `test_is_cached_false_when_missing` and `test_is_cached_true_when_present` (monkeypatch `faster_whisper.utils.download_model`: raises for `local_files_only=True` in the first case, returns a path in the second).
  - `test_download_reports_progress`: a fake `download_model` calls the given `tqdm_class(total=100)` and `.update(40)`; after `download` returns, `state.total_bytes == 100`, `state.done_bytes == 100`, `state.active is False`, `state.error is None`.
  - `test_download_failure_sets_error`: fake raises `OSError("offline")`; `download` raises and `state.error == "offline"`, `active is False`.
  - `test_ensure_loaded_downloads_when_uncached`: with `is_cached` false, `ensure_loaded` calls `download` once and passes its returned folder to the (faked) `WhisperModel`.
  - `test_ensure_loaded_offline_raises_and_sets_last_error`: `download` raises; `ensure_loaded` re-raises and `status["last_error"]` is set (no endless `loading`: `loading` is false afterwards).
- [ ] **Step 2: Run** `pytest tests/test_model_download.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `backend/model_download.py` and wire it into `ensure_loaded` and `status`. One `DownloadState` lives on the `WhisperTranscriber`.
- [ ] **Step 4: Frontend.** In `refreshHealth()` (`frontend/app.js`), when `w.download.active` show a banner "Downloading the speech model (one time only): {done} of {total} ({percent}%)"; when `w.download.error` show "Could not download the speech model. Check your internet connection." with a Retry button that POSTs `/api/whisper/preload`. Keep the existing "Loading model..." text for the load step.
- [ ] **Step 5: Verify in the app.** Start the app against a temporary empty Hugging Face cache (`$env:HF_HOME` pointing at an empty temp folder, and the owner's real cache untouched), open it in the built-in browser, and confirm the banner appears with moving numbers. Then block the network (set `$env:HF_HUB_OFFLINE=1`) and confirm the error and Retry show and the app stays usable. Delete the temp cache afterwards. Expected: both screenshots look right. Note in the commit that the real multi-GB download was observed or was not.
- [ ] **Step 6: Run** the full suite. Expected: all pass.
- [ ] **Step 7: Commit** `feat: show progress while the speech model downloads on first launch`.

### Task 3: Runtime and staging build with a secrets scan

**Files:**
- Create: `installer/build_runtime.ps1`, `installer/stage_app.ps1`, `installer/check_staging.py`, `installer/smoke.py`
- Modify: `.gitignore` (add `installer/build/`)
- Test: `tests/test_installer_check.py`

**Interfaces:**
- `installer/build_runtime.ps1 -Out <dir>`: downloads `python-3.14.2-embed-amd64.zip` from python.org, verifies a SHA-256 pinned in the script (look the hash up from python.org's release page and cite it in a comment), unzips to `<dir>\runtime`, rewrites `python314._pth` to the lines `python314.zip`, `.`, `Lib\site-packages`, `..\app`, `import site` (isolated mode would otherwise not see `backend`), and runs the host Python 3.14 `-m pip install --target <dir>\runtime\Lib\site-packages -r requirements.txt` (so `backend/transcriber.py`'s `sys.prefix\Lib\site-packages\nvidia` lookup finds the CUDA DLLs). Removes `__pycache__` folders and `*.dist-info\RECORD`-independent junk only if safe; measures and prints the folder size.
- `installer/stage_app.ps1 -Out <dir>`: `git archive HEAD` extracted to `<dir>\app` (tracked files only), then deletes `tests`, `docs`, `evals`, `installer`, `.claude`, `requirements-dev.txt`, `requirements-evals.txt`; runs `scripts\download_models.py --dest <dir>\app\models --no-whisper` using the runtime's Python.
- `installer/check_staging.py`: `scan(root: Path) -> list[str]` returns one human-readable problem per finding; CLI `python installer/check_staging.py <dir>` exits 1 and prints them when any. Flags: files named `config.json`, `speakers.json`, `*.wav`, `*.log`, `.env`; any directory named `.venv`, `.git`, `.worktrees`, `evals\data`; text files containing `discord.com/api/webhooks`, `joshu`, `entropy`, `@gmail.com`, `C:\Users\`. Binary files are skipped for the text patterns. Pattern list lives in one constant so a maintainer can extend it.
- `installer/smoke.py`: run with the runtime's Python from `<dir>\app` as the only working folder; imports `backend.main`, `faster_whisper`, `sherpa_onnx`, `ctranslate2`, `pyaudiowpatch`; builds `IsolatedSpeakers(models_dir)` and diarizes 10 s of generated audio to prove the subprocess path works under the `._pth` isolation; prints `OK` and exits 0.

- [ ] **Step 1: Write failing tests** `test_scan_flags_each_forbidden_name` (parametrised over `config.json`, `speakers.json`, `a.wav`, `echo_notes.log`, `.env`, a `.venv` folder), `test_scan_flags_webhook_and_personal_text` (a `.py` file containing `https://discord.com/api/webhooks/1/x`, another with `C:\Users\someone`), `test_scan_ignores_binary_and_clean_tree` (a clean tree and a `.onnx` file containing the bytes `joshu` produce no findings), `test_cli_exit_code` (clean → 0, dirty → 1).
- [ ] **Step 2: Run** `pytest tests/test_installer_check.py -q`. Expected: FAIL (module missing).
- [ ] **Step 3: Implement** `check_staging.py`.
- [ ] **Step 4: Write** the two PowerShell scripts and `smoke.py` to the interfaces above.
- [ ] **Step 5: Build and verify** into `installer\build\`: run `build_runtime.ps1` then `stage_app.ps1`; run `installer\build\runtime\python.exe installer\smoke.py` with `PATH` stripped to `C:\Windows\System32` so the owner's Python cannot leak in. Expected: prints `OK`. Run `check_staging.py installer\build`. Expected: exit 0. Record the runtime folder size.
- [ ] **Step 6: Non-ASCII path.** Copy `installer\build\` to a folder whose name contains Chinese characters and a space, and run the same smoke test from there. Expected: `OK`.
- [ ] **Step 7: Commit** `feat: build a private Python runtime and stage the app for the installer`.

### Task 4: The Inno Setup installer, README and a test install

**Files:**
- Create: `installer/echo-notes.iss`, `installer/build.ps1`
- Modify: `README.md`, `.gitignore` (add `installer/output/`)

**Interfaces:**
- `installer/build.ps1`: runs Task 3's two scripts into `installer\build\`, runs `check_staging.py` (build stops if it fails), then `iscc installer\echo-notes.iss`, writing `installer\output\EchoNotes-Setup.exe` and `EchoNotes-Setup.exe.sha256`. The version number comes from one `$Version` variable at the top.
- `echo-notes.iss` settings that must be present: fixed `AppId` GUID, `PrivilegesRequired=lowest`, `DefaultDirName={localappdata}\Programs\EchoNotes`, `CloseApplications=yes`, `ExtraDiskSpaceRequired` of about 4 GB, `Compression=lzma2`, `SolidCompression=yes`, files from `installer\build\runtime` to `{app}\runtime` and `installer\build\app` to `{app}\app` with `ignoreversion`, and `Excludes` or `onlyifdoesntexist` so an existing `config.json`, `speakers.json` and `models\` are never overwritten. Start-menu icon and optional desktop icon run `{app}\runtime\pythonw.exe` with parameter `launch.py` and working dir `{app}\app`, icon `echo_notes.ico`. A `[Run]` entry offers "Launch Echo Notes". `[UninstallDelete]` removes `{app}\runtime` and the app files only; meetings in the user's notes folder are never touched.
- README: a "Download and install" section above the developer setup: where to get the `.exe`, the one-time speech-model download, the SmartScreen "unknown publisher" steps (More info, then Run anyway) and why, that updates are run-over-the-top, how to uninstall, what stays behind (settings, voices, the Hugging Face model cache, and where it is), and the same "what leaves your PC" note.

- [ ] **Step 1: Install Inno Setup 6** if `iscc` is missing: `winget install JRSoftware.InnoSetup` (a tool install, tell the owner). Check `iscc /?` runs.
- [ ] **Step 2: Write** `echo-notes.iss` and `build.ps1`.
- [ ] **Step 3: Build.** Run `installer\build.ps1`. Expected: the exe and its `.sha256` exist; note the size. If it is over 1.5 GB, change the build to leave `nvidia\` out of the installer and add a first-launch CUDA download (only when `nvidia-smi` finds a GPU) as a follow-up task; tell the owner before doing that.
- [ ] **Step 4: Silent test install.** `EchoNotes-Setup.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /DIR="<temp folder with a Chinese name>"`; then run the installed `runtime\pythonw.exe launch.py` with `ECHO_NOTES_PORT` set to a spare port and a stripped `PATH`, wait for `/api/health`, confirm it returns `status: ok` and that no `config.json` from the owner exists in the install. Then install again over it after changing `config.json` and confirm the change survived, then run the uninstaller silently and confirm `runtime\` is gone. Expected: all four checks pass.
- [ ] **Step 5: Scan the built installer.** Extract it (`innounp` or install silently to a temp folder) and run `check_staging.py` on the result. Expected: exit 0.
- [ ] **Step 6: Commit** `feat: Inno Setup installer and README install guide`, push `feat/installer`, open a PR whose body lists what was tested and what was not (no clean-Windows-account or VM test, no real full-size Whisper download if skipped, unsigned). Give the owner PowerShell steps for a clean-machine test (Windows Sandbox is the easiest) and for attaching the exe to a release. Do not publish a release.

## Self-review notes

- Spec coverage: installer (T4), no prerequisites (T3), per-user install (T4), shortcuts/uninstall (T4), first-run progress (T2), CPU fallback already in `transcriber.py` and checked by the smoke run (T3), upgrade keeps data (T4 step 4), README (T4), no secrets (T3 scan, T4 step 5), size call (T4 step 3).
- Names used across tasks: `DownloadState`, `is_cached`, `download`, `scan`, `check_staging.py`, `installer\build\{runtime,app}`.
