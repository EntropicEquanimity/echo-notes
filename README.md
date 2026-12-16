# Echo Notes — Local Meeting Note Taker

A **100% local, private** desktop meeting note taker for Windows that listens to **any audio you hear** (Zoom, Teams, Google Meet, Discord, YouTube, podcasts, videos) plus your **microphone**, transcribes live using **Whisper**, and generates clean **Markdown notes** using **Ollama** — with zero cloud APIs or subscriptions.

## Features
- **Captures Any Audio You Hear (Windows WASAPI Loopback):** Works on speakers, USB headsets, and Bluetooth headphones with no Stereo Mix or virtual audio cable setup.
- **Dual-Stream Capture (System Audio + Mic):** Automatically separates **System Audio** (people on the call / video) from **You** (your microphone), with independent live audio level meters and toggles.
- **Live Local Transcription (Whisper + NVIDIA GPU):** Uses `faster-whisper` with automatic CUDA GPU acceleration (falls back cleanly to CPU `int8`) and built-in Silero VAD silence filtering.
- **Live Jottings:** Jot down quick bullets during a meeting — Echo Notes weaves them into the AI summary with extra context from the transcript.
- **Structured Local AI Notes (Ollama):** Streams structured Markdown notes locally using your installed Ollama models (e.g., `gemma2:9b`), with 5 built-in templates (Standard Meeting, Executive Brief, 1-on-1, Lecture/Video/Podcast, Technical Sync) and custom focus instructions.
- **Markdown-First Storage:** Every meeting is saved as a human-readable `.md` file with YAML frontmatter in `Documents\EchoNotes` (configurable in Settings), ready for Obsidian, Notion, or VS Code. Interactive action-item checkboxes save directly back to the file.
- **Ask Your Meeting AI:** Ask follow-up questions against any meeting's notes and full transcript locally.
- **Import Pre-Recorded Audio:** Transcribe and summarize `.wav`, `.mp3`, `.m4a`, `.mp4`, or `.webm` files.
- **Future-Ready:** Includes `visual_captures` metadata hooks for adding presentation/slide screen capture later.

## Quick Start
Double-click **`start_echo_notes.bat`** (or run from PowerShell):

```powershell
.\.venv\Scripts\python.exe launch.py
```

Echo Notes opens automatically in a clean standalone app window at `http://127.0.0.1:8765`.
