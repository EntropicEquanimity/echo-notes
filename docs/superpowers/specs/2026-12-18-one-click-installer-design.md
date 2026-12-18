# One-click Windows installer: design

Status: approved by the owner on 2026-12-18 (short design, small change).

## Intent
Non-technical people should get Echo Notes by downloading one file from the GitHub release page and double-clicking it. Today setup needs Python 3.14, a virtual environment, `pip install` and a model script, all typed in PowerShell. The reference product the owner named ("antro" / "antro-studio") was not identified; the design follows the owner's description, not that product.

## Goals
- `EchoNotes-Setup.exe`, built with Inno Setup, attached to a GitHub release.
- Nothing to install beforehand: it carries its own Python and libraries.
- Per-user install (no admin prompt) into `%LOCALAPPDATA%\Programs\EchoNotes`. The app writes `config.json`, `speakers.json` and `models/` next to its code, so a Program Files install would break it.
- Start-menu entry and optional desktop icon (`echo_notes.ico`), a "launch now" box at the end, and an uninstaller.
- First launch downloads the Whisper model with a visible progress bar and a plain "one-time download" message.
- Works without an NVIDIA GPU (CPU fallback already exists); uses the GPU when present.
- Upgrade = run a newer installer over the old one. It keeps `config.json`, `speakers.json`, `models/` and the meetings folder (already outside the install folder).
- README gets a "Download and install" section; developer setup stays below it.

## Non-goals
- Code signing (costs money): the README says Windows SmartScreen will show "unknown publisher" and how to continue.
- Auto-update, macOS/Linux, a Microsoft Store listing.
- Changing how the app works.

## Anti-goals
- The installer must never contain the owner's `config.json` (it holds a Discord webhook), `speakers.json`, audio, models, logs, `.venv` copies of the owner's PC, or personal paths. It is built from git-tracked files plus a freshly built runtime, never from the working folder.
- Uninstall must not delete the user's meetings.

## Constraints
- Python 3.14 (the tested version) and `requirements.txt` as pinned; sherpa-onnx 2.0.4.
- The CUDA libraries dominate size (the owner's `.venv` is 2.5 GB). GitHub allows 2 GB per release file.

## Approaches considered
1. **Inno Setup installer with an embedded Python runtime (chosen).** Familiar double-click Windows flow, handles shortcuts, uninstall and upgrades, no extra dependency for the user. Cost: a large file, and a build script to maintain.
2. **PyInstaller / Nuitka single exe.** Smaller moving parts for the user, but fragile with CTranslate2, onnxruntime and CUDA DLLs, and slow to rebuild.
3. **A bootstrap script (`install.ps1` / bat) that downloads Python and pip-installs.** Tiny download, but needs internet for gigabytes at install time, fails in less friendly ways, and PowerShell script warnings frighten non-technical users.

## Decisions
- Build script `installer/build.ps1` makes the runtime from the python.org embeddable build of Python 3.14 plus `requirements.txt`, then runs Inno Setup (`installer/echo-notes.iss`). The runtime is built in a clean folder outside the repo.
- Launcher: a shortcut runs the bundled `pythonw.exe launch.py` (same as `start_echo_notes.bat`).
- First-run model download reuses `scripts/download_models.py` logic and reports progress to the app window. The small speaker models (~35 MB) are bundled.
- Size call (builder's, measure first): bundle the CUDA libraries if the installer stays under about 1.5 GB; otherwise download them on first launch only when an NVIDIA GPU is detected.
- Release flow: build, install on a clean Windows user account or VM, run the app, then attach the `.exe` and its SHA-256 to a GitHub release. No release is published without the owner's yes.

## Left to the builder
Exact Inno Setup script layout, progress-bar UI in the existing frontend, how upgrade skips existing user files, and the test for "no secrets in the installer".

## Done when
A clean Windows account can install from the `.exe`, start the app from the Start menu, finish first-run downloads, record and transcribe a short clip, then uninstall leaving meetings intact; an upgrade install keeps settings; a scan of the installer contents finds no `config.json`, webhook, audio, or personal path; README documents it.
