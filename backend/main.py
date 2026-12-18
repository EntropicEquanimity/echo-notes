from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional
from urllib.parse import quote

import httpx
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from . import share, translate
from .audio_capture import (
    TARGET_SAMPLE_RATE,
    AlignedWavWriter,
    AudioChunk,
    DualAudioCapture,
    list_audio_devices,
)
from .audio_export import mix_to_mp3
from .config import PROJECT_ROOT, AppSettings, load_settings, save_settings
from .diarize_process import IsolatedSpeakers
from .export import build_export, safe_filename
from .lifecycle import IdleShutdown
from .llm import Engine, engines
from .llm_server import LlamaServer
from .redo import RedoQueue, audio_path, delete_audio, existing_audio, set_redo_state
from .security import OwnWindowOnly
from .speakers import VoiceStore
from .storage import (
    MarkdownStorage,
    MeetingRecord,
    Sidecar,
    TranscriptSegment,
    clean_name,
    generate_meeting_id,
)
from .summarizer import NOTE_TEMPLATES, Summarizer
from .transcriber import (
    AVAILABLE_WHISPER_MODELS,
    WhisperTranscriber,
    allowed_languages,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("echo_notes.main")
# Its INFO lines carry request addresses, and a Discord webhook address is a secret
logging.getLogger("httpx").setLevel(logging.WARNING)

FRONTEND_DIR = PROJECT_ROOT / "frontend"
MODELS_DIR = PROJECT_ROOT / "models"
# How long Stop waits for the last live lines before saving without them
STOP_WAIT_SECONDS = 3.0
# How long closing waits for recordings being saved
CLOSE_WAIT_SECONDS = 15.0
IDLE_POLL_SECONDS = 1.0
# Names that stand for "nobody in particular" and are never remembered as a person
_GENERIC_NAME_RE = re.compile(r"speaker \d+|you|system audio|audio|transcript", re.IGNORECASE)

app = FastAPI(title="Echo Notes", version="1.0.0")
app.add_middleware(OwnWindowOnly)


class RecordingStartRequest(BaseModel):
    title: str = ""
    template: Optional[str] = None
    capture_system: Optional[bool] = None
    capture_mic: Optional[bool] = None
    system_device_index: Optional[int] = None
    mic_device_index: Optional[int] = None


class JottingUpdateRequest(BaseModel):
    jottings: str


class MeetingUpdateRequest(BaseModel):
    title: Optional[str] = None
    notes: Optional[str] = None
    jottings: Optional[str] = None
    tags: Optional[list[str]] = None
    template: Optional[str] = None


class SummarizeRequest(BaseModel):
    template: Optional[str] = None
    custom_instructions: str = ""
    auto_title: bool = False


class AskRequest(BaseModel):
    question: str


class TranscriptImportRequest(BaseModel):
    title: str = "Imported Transcript"
    transcript_text: str
    template: str = "meeting"


class SpeakerNameRequest(BaseModel):
    label: str
    name: str = ""
    is_me: bool = False


class SpeakerRenameRequest(BaseModel):
    name: str


class ShareRequest(BaseModel):
    content: str = "notes"
    lang: str = ""  # translation target, when mode uses one
    mode: str = "original"
    digest: str  # of the preview that was shown, so nothing else is sent


class TranslateRequest(BaseModel):
    target: str


class LiveSession:
    """One recording: its meeting and the live transcription feeding it."""

    def __init__(self, meeting: MeetingRecord) -> None:
        self.meeting = meeting
        self.chunks: queue.Queue[Optional[AudioChunk]] = queue.Queue()
        self.lock = threading.Lock()  # guards meeting.transcript
        self.pending = 0
        self.thread: Optional[threading.Thread] = None

    def snapshot(self) -> MeetingRecord:
        with self.lock:
            return self.meeting.model_copy(update={"transcript": list(self.meeting.transcript)})


class AppState:
    def __init__(self, transcriber=None, speakers=None) -> None:
        self.settings: AppSettings = load_settings()
        self.storage = MarkdownStorage(self.settings.notes_dir)
        self.transcriber = transcriber or WhisperTranscriber()
        self.speakers = speakers or IsolatedSpeakers(MODELS_DIR)
        self.llm_server = self._new_llm_server()
        # How sharing and translation reach outside this PC
        self.gh_run = subprocess.run
        self.http_client: Optional[httpx.Client] = None  # None: one per request
        # Set once the app starts closing
        self.closing = False
        self._closed = False
        self._closing_lock = asyncio.Lock()
        self._voice_store: Optional[tuple[Path, VoiceStore]] = None
        self.redo = RedoQueue(
            storage=self.storage,
            transcriber=self.transcriber,
            speakers=self.speakers,
            get_store=self.voice_store,
            get_settings=lambda: self.settings,
            notify=self._notify_redo,
            on_idle=self.release_transcriber,
        )

        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.ws_clients: set[WebSocket] = set()

        # Live recording state
        self.is_recording: bool = False
        self.capture: Optional[DualAudioCapture] = None
        self.session: Optional[LiveSession] = None
        self.recording_warnings: list[str] = []
        # Stopped recordings whose rough transcript is not complete yet
        self.finalizing: set[str] = set()
        self._finalized = threading.Condition()

    def _new_llm_server(self) -> LlamaServer:
        return LlamaServer(self.settings.llm_server_command, self.settings.llm_url)

    def engine(self) -> Optional[Engine]:
        """The chosen engine, and only that one: nothing ever falls back to another."""
        return engines(self.settings, self.llm_server).get(self.settings.ai_engine)

    def start_llm_server(self) -> None:
        """Have the local server loading before it is first needed."""
        server = self.llm_server
        if self.settings.ai_engine != "local" or not server.command:
            return

        def _start() -> None:
            try:
                server.ensure()
            except Exception as exc:
                logger.warning("%s", exc)

        threading.Thread(target=_start, name="llm-server", daemon=True).start()

    def apply_llm_settings(self, before: AppSettings) -> None:
        now = self.settings
        if (before.llm_url, before.llm_server_command) != (now.llm_url, now.llm_server_command):
            self.llm_server.stop()  # only one that this app started
            self.llm_server = self._new_llm_server()
        elif before.ai_engine == now.ai_engine:
            return
        self.start_llm_server()

    async def shutdown(self) -> None:
        """Save any recording, leave unfinished passes pending, and stop what this app started."""
        self.closing = True
        async with self._closing_lock:
            if self._closed:
                return
            self.redo.stop()
            if self.is_recording and self.capture:
                session, capture = self.take_recording()
                try:
                    await asyncio.to_thread(self.finish_recording, session, capture, False)
                except Exception:
                    logger.exception("Could not save the recording while closing")
            await asyncio.to_thread(self.wait_finalized, CLOSE_WAIT_SECONDS)
            close_speakers = getattr(self.speakers, "close", None)
            if close_speakers:
                await asyncio.to_thread(close_speakers)
            await asyncio.to_thread(self.llm_server.stop)
            self._closed = True

    @property
    def current_meeting(self) -> Optional[MeetingRecord]:
        return self.session.meeting if self.session else None

    @property
    def pending_chunks(self) -> int:
        return self.session.pending if self.session else 0

    def voice_store(self) -> VoiceStore:
        with self.storage.lock:
            path = Path(self.storage.notes_dir) / "speakers.json"
            if self._voice_store is None or self._voice_store[0] != path:
                self._voice_store = (path, VoiceStore(path))
            return self._voice_store[1]

    def is_busy(self) -> bool:
        """Recording, or still working on a recording."""
        return self.is_recording or bool(self.finalizing) or not self.redo.is_idle()

    def release_transcriber(self) -> None:
        """Free graphics memory for the summarizer, unless speech work is waiting for the model."""
        if not self.is_busy():
            self.transcriber.unload()

    def meeting_payload(self, meeting: MeetingRecord) -> dict:
        notes_dir = self.storage.notes_dir
        with self.storage.lock:
            sidecar = Sidecar(notes_dir, meeting.id).load()
        data = meeting.model_dump()
        data["redo"] = sidecar.get("redo")
        data["suggestions"] = sidecar.get("suggestions") or {}
        channels = sorted(existing_audio(notes_dir, meeting.id))
        data["has_audio"] = bool(channels)
        data["audio_channels"] = channels
        data["people"] = sidecar.get("people") or {}
        # Stored by source text, so a changed line loses its translation; the page wants line ids
        keys = {s.id: translate.text_key(s.text) for s in meeting.transcript}
        translations = {
            target: {sid: lines[key] for sid, key in keys.items() if key in lines}
            for target, lines in (sidecar.get("translations") or {}).items()
        }
        data["translations"] = {t: lines for t, lines in translations.items() if lines}
        return data

    def _notify_redo(self, meeting_id: str, stage: str, progress: float) -> None:
        self.broadcast_threadsafe(
            {
                "type": "redo",
                "meeting_id": meeting_id,
                "stage": stage,
                "progress": round(progress, 3),
            }
        )

    def broadcast_threadsafe(self, payload: dict) -> None:
        if not self.loop or not self.ws_clients:
            return
        asyncio.run_coroutine_threadsafe(self.broadcast(payload), self.loop)

    async def broadcast(self, payload: dict) -> None:
        if not self.ws_clients:
            return
        message = json.dumps(payload)
        dead: list[WebSocket] = []
        for ws in list(self.ws_clients):
            try:
                await ws.send_text(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.ws_clients.discard(ws)

    def _transcribe_worker(self, session: LiveSession) -> None:
        def _tell(payload: dict) -> None:
            # A stopped recording finishing its last chunks must not show up in a new one
            if self.session is session:
                self.broadcast_threadsafe(payload)

        while True:
            chunk = session.chunks.get()
            if chunk is None:
                break
            try:
                _tell({"type": "transcribing", "pending": session.pending})
                text, lang = self.transcriber.transcribe_block(
                    chunk.audio,
                    allowed=allowed_languages(
                        self.settings.whisper_language, self.settings.spoken_languages
                    ),
                    script=self.settings.chinese_script,
                    model_name=self.settings.whisper_model,
                    device_pref=self.settings.whisper_device,
                )
                if text:
                    seg = TranscriptSegment(
                        timestamp=chunk.timestamp,
                        source=chunk.source,
                        speaker=chunk.speaker,
                        text=text,
                        lang=lang,
                    )
                    with session.lock:
                        session.meeting.transcript.append(seg)
                        session.meeting.transcript.sort(key=lambda s: s.timestamp)
                    _tell({"type": "segment", "segment": seg.model_dump()})
            except Exception as exc:
                logger.exception("Chunk transcription failed: %s", exc)
                _tell({"type": "warning", "message": f"Transcription error: {exc}"})
            finally:
                session.pending = max(0, session.pending - 1)
                _tell({"type": "transcribing", "pending": session.pending})

    def take_recording(self) -> tuple[LiveSession, DualAudioCapture]:
        """Detach the running recording, so a new one can start while this one is saved."""
        session, capture = self.session, self.capture
        self.session = None
        self.capture = None
        self.is_recording = False
        with self._finalized:
            self.finalizing.add(session.meeting.id)
        return session, capture

    def finish_recording(
        self, session: LiveSession, capture: DualAudioCapture, queue_redo: bool = True
    ) -> MeetingRecord:
        """Save the rough transcript, then hand the meeting to the accurate pass."""
        try:
            duration = capture.stop()
        except Exception:
            logger.exception("Could not stop audio capture cleanly")
            duration = round(capture.elapsed_seconds, 1)
        session.chunks.put(None)
        session.meeting.duration_seconds = duration
        session.thread.join(STOP_WAIT_SECONDS)
        late = session.thread.is_alive()

        try:
            with self.storage.lock:
                saved = self.storage.save(session.snapshot())
                set_redo_state(self.storage.notes_dir, saved.id, "pending")
        except Exception:
            self._done_finalizing(session.meeting.id)
            raise

        def _finalize() -> None:
            try:
                if late:
                    session.thread.join()
                    with self.storage.lock:
                        current = self.storage.get(saved.id)
                        if current is None:
                            return
                        current.transcript = session.snapshot().transcript
                        self.storage.save(current)
                if queue_redo:
                    self.redo.add(saved.id)
            except Exception:
                logger.exception("Could not finish saving %s", saved.id)
            finally:
                self._done_finalizing(saved.id)

        if late:
            threading.Thread(target=_finalize, name="finalize", daemon=True).start()
        else:
            _finalize()
        return saved

    def _done_finalizing(self, meeting_id: str) -> None:
        with self._finalized:
            self.finalizing.discard(meeting_id)
            self._finalized.notify_all()

    def wait_finalized(self, timeout: Optional[float] = None) -> bool:
        with self._finalized:
            return self._finalized.wait_for(lambda: not self.finalizing, timeout)


state = AppState()


_background_tasks: set[asyncio.Task] = set()


async def _watch_pages(idle: Optional[IdleShutdown] = None) -> None:
    """Close the app once its window has been gone for a while."""
    idle = idle or IdleShutdown()
    while True:
        await asyncio.sleep(IDLE_POLL_SECONDS)
        if idle.should_exit(len(state.ws_clients), state.is_recording):
            logger.info("The window was closed: shutting down.")
            await state.shutdown()
            _exit_in_background()
            return


def _download_speech_model() -> None:
    try:
        state.transcriber.ensure_downloaded(state.settings.whisper_model)
    except Exception:
        pass  # the reason is in transcriber.status["download"]["error"], and Retry tries again


@app.on_event("startup")
async def on_startup() -> None:
    state.loop = asyncio.get_running_loop()
    state.start_llm_server()
    state.redo.resume_pending()
    _background_tasks.add(asyncio.create_task(_watch_pages()))
    # First launch: fetch the speech model now, with progress in the window, instead of
    # leaving the first recording to wait for it. A model already on this PC is not touched.
    threading.Thread(target=_download_speech_model, name="whisper-download", daemon=True).start()


@app.on_event("shutdown")
async def on_shutdown() -> None:
    await state.shutdown()  # Ctrl+C and the like


@app.get("/")
async def serve_index():
    # Each script and style address carries the file's change time, so the
    # window never runs a copy the browser saved before an update.
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    for asset in FRONTEND_DIR.iterdir():
        stamped = f'/static/{asset.name}?v={asset.stat().st_mtime_ns}"'
        html = html.replace(f'/static/{asset.name}"', stamped)
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/api/health")
async def get_health():
    engine = state.engine()
    ai = None
    if engine is not None:
        ai = {
            "id": engine.id,
            "label": engine.label,
            "model": engine.model_name,
            "available": engine.available(),
            # "ready" | "loading" | "down", for the local server only
            "server": await asyncio.to_thread(state.llm_server.status)
            if engine.id == "local"
            else None,
        }
    return {
        "status": "ok",
        "recording": state.is_recording,
        "paused": state.capture.is_paused if state.capture else False,
        "whisper": state.transcriber.status,
        "ai": ai,
        "notes_dir": state.settings.notes_dir,
    }


@app.get("/api/engines")
async def get_engines():
    """The engines that are installed, with who receives the transcript."""
    return {
        "selected": state.settings.ai_engine,
        "engines": [
            {
                "id": e.id,
                "label": e.label,
                "company": e.company,
                "warning": e.warning,
            }
            for e in engines(state.settings).values()
            if e.available()
        ],
    }


@app.get("/api/devices")
async def get_devices():
    try:
        return list_audio_devices()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/templates")
async def get_templates():
    return {
        "templates": [
            {"id": k, "name": v["name"], "description": v["description"]}
            for k, v in NOTE_TEMPLATES.items()
        ],
        "whisper_models": AVAILABLE_WHISPER_MODELS,
    }


@app.get("/api/settings")
async def get_settings():
    return state.settings.model_dump()


@app.put("/api/settings")
async def update_settings(new_settings: AppSettings):
    moved = Path(new_settings.notes_dir) != Path(state.storage.notes_dir)
    if moved and state.is_busy():
        raise HTTPException(
            status_code=409,
            detail="Change the notes folder after the recording and its accurate pass finish.",
        )
    before = state.settings
    state.settings = save_settings(new_settings)
    state.storage.set_notes_dir(state.settings.notes_dir)
    await asyncio.to_thread(state.apply_llm_settings, before)
    if moved:
        state.redo.resume_pending()
    return state.settings.model_dump()


@app.post("/api/whisper/preload")
async def preload_whisper():
    try:
        await asyncio.to_thread(
            state.transcriber.ensure_loaded,
            state.settings.whisper_model,
            state.settings.whisper_device,
        )
        return state.transcriber.status
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/recording/status")
async def get_recording_status():
    return {
        "recording": state.is_recording,
        "paused": state.capture.is_paused if state.capture else False,
        "elapsed": round(state.capture.elapsed_seconds, 1) if state.capture else 0.0,
        "pending_chunks": state.pending_chunks,
        "warnings": state.recording_warnings,
        "meeting": state.session.snapshot().model_dump() if state.session else None,
    }


@app.post("/api/recording/start")
async def start_recording(req: RecordingStartRequest):
    if state.closing:
        raise HTTPException(status_code=503, detail="Echo Notes is closing.")
    if state.is_recording:
        raise HTTPException(status_code=400, detail="A recording is already in progress.")

    capture_sys = (
        req.capture_system if req.capture_system is not None else state.settings.capture_system
    )
    capture_mic = (
        req.capture_mic if req.capture_mic is not None else state.settings.capture_mic
    )
    if not capture_sys and not capture_mic:
        raise HTTPException(
            status_code=400, detail="Enable at least System Audio or Microphone."
        )

    sys_idx = (
        req.system_device_index
        if req.system_device_index is not None
        else state.settings.system_device_index
    )
    mic_idx = (
        req.mic_device_index
        if req.mic_device_index is not None
        else state.settings.mic_device_index
    )

    now = datetime.now()
    meeting_id = generate_meeting_id()
    title = req.title.strip() or f"Meeting — {now.strftime('%b %d, %I:%M %p')}"
    template = req.template or state.settings.default_template

    # Always recorded: the accurate pass works from it. "Keep audio" only decides what happens after.
    audio_paths = {
        source: audio_path(state.storage.notes_dir, meeting_id, source)
        for source in ("system", "mic")
    }

    meeting = MeetingRecord(
        id=meeting_id,
        title=title,
        created_at=now.isoformat(timespec="seconds"),
        duration_seconds=0.0,
        template=template,
        whisper_model=state.settings.whisper_model,
        sources=[],
    )

    session = LiveSession(meeting)
    session.thread = threading.Thread(
        target=state._transcribe_worker, args=(session,), name="whisper-worker", daemon=True
    )
    session.thread.start()

    # Preload Whisper in background so first chunk transcribes immediately
    threading.Thread(
        target=lambda: state.transcriber.ensure_loaded(
            state.settings.whisper_model, state.settings.whisper_device
        ),
        daemon=True,
    ).start()

    def _on_chunk(chunk: AudioChunk):
        session.pending += 1
        session.chunks.put(chunk)

    def _on_levels(sys_lvl: float, mic_lvl: float, elapsed: float):
        state.broadcast_threadsafe(
            {
                "type": "levels",
                "system": sys_lvl,
                "mic": mic_lvl,
                "elapsed": elapsed,
            }
        )

    capture = DualAudioCapture(
        capture_system=capture_sys,
        capture_mic=capture_mic,
        system_device_index=sys_idx,
        mic_device_index=mic_idx,
        vad_threshold=state.settings.vad_threshold,
        silence_duration=state.settings.silence_duration,
        max_chunk_duration=state.settings.max_chunk_duration,
        on_chunk=_on_chunk,
        on_levels=_on_levels,
        audio_paths=audio_paths,
    )
    try:
        capture.start()
    except Exception as exc:
        session.chunks.put(None)
        raise HTTPException(status_code=500, detail=str(exc))

    meeting.sources = list(capture.active_sources)
    meeting.audio_file = str(audio_paths[capture.active_sources[0]])
    state.session = session
    state.capture = capture
    state.is_recording = True
    state.recording_warnings = list(capture.warnings)

    await state.broadcast(
        {
            "type": "status",
            "recording": True,
            "paused": False,
            "meeting": meeting.model_dump(),
            "warnings": state.recording_warnings,
        }
    )
    return {
        "recording": True,
        "meeting": meeting.model_dump(),
        "warnings": state.recording_warnings,
    }


@app.post("/api/recording/pause")
async def pause_recording():
    if not state.is_recording or not state.capture:
        raise HTTPException(status_code=400, detail="Not recording.")
    state.capture.pause()
    await state.broadcast({"type": "status", "recording": True, "paused": True})
    return {"paused": True}


@app.post("/api/recording/resume")
async def resume_recording():
    if not state.is_recording or not state.capture:
        raise HTTPException(status_code=400, detail="Not recording.")
    state.capture.resume()
    await state.broadcast({"type": "status", "recording": True, "paused": False})
    return {"paused": False}


@app.post("/api/recording/jotting")
async def update_live_jotting(req: JottingUpdateRequest):
    if state.current_meeting:
        state.current_meeting.jottings = req.jottings
    return {"ok": True}


@app.post("/api/recording/stop")
async def stop_recording():
    if not state.is_recording or not state.capture or not state.current_meeting:
        raise HTTPException(status_code=400, detail="No active recording.")

    session, capture = state.take_recording()
    meeting = await asyncio.to_thread(state.finish_recording, session, capture)

    await state.broadcast(
        {
            "type": "status",
            # A new recording may have started while this one was being saved
            "recording": state.is_recording,
            "paused": state.capture.is_paused if state.capture else False,
            "saved_meeting_id": meeting.id,
        }
    )
    return state.meeting_payload(meeting)


@app.get("/api/meetings")
async def list_meetings(q: str = ""):
    return [m.model_dump() for m in state.storage.list_meetings(query=q)]


@app.get("/api/meetings/{meeting_id}")
async def get_meeting(meeting_id: str):
    rec = state.storage.get(meeting_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Meeting not found.")
    return state.meeting_payload(rec)


@app.put("/api/meetings/{meeting_id}")
async def update_meeting(meeting_id: str, req: MeetingUpdateRequest):
    with state.storage.lock:
        rec = state.storage.get(meeting_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Meeting not found.")
        if req.title is not None and req.title.strip():
            rec.title = req.title.strip()
        if req.notes is not None:
            rec.notes = req.notes
        if req.jottings is not None:
            rec.jottings = req.jottings
        if req.tags is not None:
            rec.tags = req.tags
        if req.template is not None:
            rec.template = req.template
        saved = state.storage.save(rec)
    return state.meeting_payload(saved)


@app.delete("/api/meetings/{meeting_id}")
async def delete_meeting(meeting_id: str):
    with state.storage.lock:
        if not state.storage.delete(meeting_id):
            raise HTTPException(status_code=404, detail="Meeting not found.")
        Sidecar(state.storage.notes_dir, meeting_id).delete()
    state.redo.forget(meeting_id)
    delete_audio(state.storage.notes_dir, meeting_id)
    return {"deleted": True}


class RedoRequest(BaseModel):
    """How many people were there, if the owner says. Left empty, it is worked out."""

    others: Optional[int] = Field(None, ge=1, le=20)  # heard through the computer
    at_mic: Optional[int] = Field(None, ge=1, le=20)


@app.post("/api/meetings/{meeting_id}/redo")
async def redo_meeting(meeting_id: str, req: Optional[RedoRequest] = None):
    rec = state.storage.get(meeting_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Meeting not found.")
    if not existing_audio(state.storage.notes_dir, meeting_id):
        raise HTTPException(status_code=400, detail="This meeting has no saved audio.")
    if req is not None:  # a retry sends nothing and keeps what was said before
        with state.storage.lock:
            sidecar = Sidecar(state.storage.notes_dir, meeting_id)
            data = sidecar.load()
            if (data.get("redo") or {}).get("state") == "pending":
                raise HTTPException(
                    status_code=409, detail="Wait for the accurate pass to finish first."
                )
            # An imported file holds everyone, so it takes the count of the others
            people = {"system": req.others, "file": req.others, "mic": req.at_mic}
            data["people"] = {k: v for k, v in people.items() if v}
            sidecar.save(data)
    state.redo.add(meeting_id)
    return state.meeting_payload(rec)


@app.post("/api/meetings/{meeting_id}/speakers")
async def name_speaker(meeting_id: str, req: SpeakerNameRequest):
    """Name a speaker label in one meeting, and remember the voice behind it."""
    with state.storage.lock:
        rec = state.storage.get(meeting_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Meeting not found.")
        sidecar = Sidecar(state.storage.notes_dir, meeting_id)
        data = sidecar.load()
        if (data.get("redo") or {}).get("state") == "pending":
            raise HTTPException(
                status_code=409, detail="Name speakers after the accurate pass finishes."
            )
        lines = [s for s in rec.transcript if s.speaker == req.label]
        if not lines:
            raise HTTPException(status_code=404, detail="No such speaker in this meeting.")

        store = state.voice_store()
        name = clean_name(req.name)
        if not name and req.is_me:
            name = store.me() or "You"
        if not name:
            raise HTTPException(status_code=400, detail="Enter a name.")

        is_me = req.is_me
        voices = data.get("voices") or {}
        embedding = voices.pop(req.label, None)
        # Correcting a name typed here a moment ago must not leave the typo behind as a person
        taught = set(data.get("taught") or [])
        if req.label in taught and name.lower() != req.label.lower():
            for person in store.list():
                if person["name"].lower() == req.label.lower() and person["samples"] <= 1:
                    is_me = is_me or person["is_me"]
                    store.forget(person["id"])
            taught.discard(req.label)

        if is_me or (embedding and not _GENERIC_NAME_RE.fullmatch(name)):
            known = any(p["name"].lower() == name.lower() for p in store.list())
            store.remember(name, embedding or [], is_me=is_me)
            if embedding and not known:
                taught.add(name)

        for line in lines:
            line.speaker = name
        saved = state.storage.save(rec)

        if data:
            if embedding:
                voices[name] = embedding
            data["voices"] = voices
            data["taught"] = sorted(taught)
            data.get("suggestions", {}).pop(req.label, None)
            sidecar.save(data)
    return state.meeting_payload(saved)


@app.get("/api/speakers")
async def list_speakers():
    with state.storage.lock:
        return state.voice_store().list()


@app.put("/api/speakers/{speaker_id}")
async def rename_speaker(speaker_id: str, req: SpeakerRenameRequest):
    name = clean_name(req.name)
    if not name:
        raise HTTPException(status_code=400, detail="Enter a name.")
    with state.storage.lock:
        store = state.voice_store()
        if any(p["name"].lower() == name.lower() and p["id"] != speaker_id for p in store.list()):
            raise HTTPException(status_code=409, detail="Another person already has that name.")
        if not store.rename(speaker_id, name):
            raise HTTPException(status_code=404, detail="Speaker not found.")
        return store.list()


@app.delete("/api/speakers/{speaker_id}")
async def forget_speaker(speaker_id: str):
    with state.storage.lock:
        if not state.voice_store().forget(speaker_id):
            raise HTTPException(status_code=404, detail="Speaker not found.")
    return {"deleted": True}


def _require_engine() -> Engine:
    """The chosen engine, or an error: a transcript never goes anywhere else instead."""
    engine = state.engine()
    if engine is None:
        raise HTTPException(status_code=503, detail="Choose an AI engine in Settings.")
    if not engine.available():
        raise HTTPException(
            status_code=503,
            detail=f"{engine.label} is not installed. Choose another AI engine in Settings.",
        )
    return engine


@app.post("/api/meetings/{meeting_id}/summarize")
async def summarize_meeting(meeting_id: str, req: SummarizeRequest):
    rec = state.storage.get(meeting_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    engine = _require_engine()
    # The local server may need the graphics memory
    await asyncio.to_thread(state.release_transcriber)
    summarizer = Summarizer(engine)

    template_id = req.template or rec.template or state.settings.default_template

    async def _event_stream():
        full_notes: list[str] = []
        old_title = rec.title
        new_title = ""
        try:
            # Optional smart title generation when title is still default timestamp
            if req.auto_title and rec.title.startswith("Meeting —") and rec.transcript:
                new_title = await summarizer.generate_title(rec.transcript, fallback=rec.title)
                if new_title and new_title != rec.title:
                    yield f"data: {json.dumps({'type': 'title', 'title': new_title})}\n\n"

            async for token in summarizer.stream_notes(
                segments=rec.transcript,
                template_id=template_id,
                jottings=rec.jottings,
                custom_instructions=req.custom_instructions,
            ):
                full_notes.append(token)
                yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"

            # Read again: the accurate pass may have replaced the transcript while this ran
            with state.storage.lock:
                current = state.storage.get(meeting_id)
                if current is None:
                    raise RuntimeError("The meeting was deleted.")
                current.notes = "".join(full_notes).strip()
                current.template = template_id
                current.model = engine.model_name
                if new_title and current.title == old_title:
                    current.title = new_title
                saved = state.storage.save(current)
            payload = {"type": "done", "meeting": state.meeting_payload(saved)}
            yield f"data: {json.dumps(payload)}\n\n"
        except Exception as exc:
            logger.exception("Summarization stream error")
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"

    return StreamingResponse(_event_stream(), media_type="text/event-stream")


@app.post("/api/meetings/{meeting_id}/ask")
async def ask_meeting(meeting_id: str, req: AskRequest):
    rec = state.storage.get(meeting_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    engine = _require_engine()
    await asyncio.to_thread(state.release_transcriber)

    async def _event_stream():
        try:
            async for token in Summarizer(engine).stream_answer(
                question=req.question,
                notes=rec.notes,
                segments=rec.transcript,
                jottings=rec.jottings,
            ):
                yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"
            yield f"data: {json.dumps({'type': 'done'})}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"

    return StreamingResponse(_event_stream(), media_type="text/event-stream")


@app.post("/api/meetings/import-audio")
async def import_audio_file(file: UploadFile = File(...), template: str = "meeting"):
    suffix = Path(file.filename or "audio.wav").suffix or ".wav"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        audio, duration = await asyncio.to_thread(
            state.transcriber._decode_audio_file_16k, tmp_path
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read audio from this file: {exc}")
    finally:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
    if audio.size == 0:
        raise HTTPException(status_code=400, detail="This file has no audio in it.")

    now = datetime.now()
    meeting_id = generate_meeting_id()
    wav_path = audio_path(state.storage.notes_dir, meeting_id, "file")
    await asyncio.to_thread(_write_wav, wav_path, audio)

    stem = Path(file.filename or "Imported Audio").stem.replace("_", " ").replace("-", " ").strip()
    rec = MeetingRecord(
        id=meeting_id,
        title=stem or f"Imported Audio — {now.strftime('%b %d')}",
        created_at=now.isoformat(timespec="seconds"),
        duration_seconds=round(duration, 1),
        template=template,
        whisper_model=state.settings.whisper_model,
        sources=["file"],
        audio_file=str(wav_path),
    )
    saved = state.storage.save(rec)
    state.redo.add(saved.id)
    return state.meeting_payload(saved)


def _write_wav(path: Path, audio) -> None:
    writer = AlignedWavWriter(path)
    try:
        writer.write(audio, audio.size / TARGET_SAMPLE_RATE)
    finally:
        writer.close()


@app.post("/api/meetings/from-transcript")
async def create_from_transcript(req: TranscriptImportRequest):
    now = datetime.now()
    segments: list[TranscriptSegment] = []
    for idx, line in enumerate(req.transcript_text.splitlines()):
        clean = line.strip()
        if not clean:
            continue
        segments.append(
            TranscriptSegment(
                timestamp=float(idx * 5),
                source="system",
                speaker="Transcript",
                text=clean,
            )
        )
    rec = MeetingRecord(
        id=generate_meeting_id(),
        title=req.title.strip() or f"Notes — {now.strftime('%b %d, %I:%M %p')}",
        created_at=now.isoformat(timespec="seconds"),
        duration_seconds=0.0,
        template=req.template,
        whisper_model="manual",
        sources=["manual"],
        transcript=segments,
    )
    saved = state.storage.save(rec)
    return saved.model_dump()


@app.post("/api/system/open-notes-folder")
async def open_notes_folder():
    folder = Path(state.settings.notes_dir)
    folder.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        os.startfile(str(folder))
    return {"opened": str(folder)}


@app.post("/api/system/open-file/{meeting_id}")
async def open_meeting_file(meeting_id: str):
    rec = state.storage.get(meeting_id)
    if not rec or not rec.file_path:
        raise HTTPException(status_code=404, detail="Meeting file not found.")
    if os.name == "nt":
        subprocess.Popen(["explorer", "/select,", rec.file_path])
    return {"opened": rec.file_path}


# --- Downloads, sharing and translation ---

_MEDIA_TYPES = {
    "txt": "text/plain; charset=utf-8",
    "md": "text/markdown; charset=utf-8",
    "srt": "application/x-subrip; charset=utf-8",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "pdf": "application/pdf",
}


def _require_meeting(meeting_id: str) -> MeetingRecord:
    rec = state.storage.get(meeting_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Meeting not found.")
    return rec


def _export_source(meeting_id: str, content: str, lang: str, mode: str):
    """The meeting, translation and language mode to export, or why there is nothing to."""
    with state.storage.lock:
        meeting = _require_meeting(meeting_id)
        sidecar = Sidecar(state.storage.notes_dir, meeting_id).load()
    has_notes = bool(meeting.notes.strip())
    has_lines = bool(meeting.transcript)
    if content == "notes" and not has_notes:
        raise HTTPException(status_code=400, detail="This meeting has no notes yet.")
    if content == "transcript" and not has_lines:
        raise HTTPException(status_code=400, detail="This meeting has no transcript.")
    if content == "both" and not (has_notes or has_lines):
        raise HTTPException(status_code=400, detail="This meeting is empty.")
    if content == "notes":
        mode = "original"  # only transcripts are translated

    translation = None
    if mode != "original":
        translation = (sidecar.get("translations") or {}).get(lang) or {}
        if not any(translate.text_key(s.text) in translation for s in meeting.transcript):
            raise HTTPException(status_code=400, detail="Translate the transcript first.")
    return meeting, translation, mode


def _build(meeting, content: str, fmt: str, translation, mode: str) -> tuple[bytes, str]:
    try:
        return build_export(meeting, content, fmt, translation, mode)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


def _attachment(filename: str) -> str:
    """A download header that keeps a title in any language, with a plain name for old clients."""
    stem, _, ext = filename.rpartition(".")
    plain = re.sub(r'[^ -~]|["\\]', "", stem).strip(" .") or "meeting"
    return f"attachment; filename=\"{plain}.{ext}\"; filename*=UTF-8''{quote(filename, safe='')}"


@app.get("/api/meetings/{meeting_id}/export")
async def export_meeting(
    meeting_id: str,
    content: str = "transcript",
    fmt: str = "docx",
    lang: str = "",
    mode: str = "original",
):
    def _make() -> tuple[bytes, str]:
        meeting, translation, used_mode = _export_source(meeting_id, content, lang, mode)
        return _build(meeting, content, fmt, translation, used_mode)

    data, filename = await asyncio.to_thread(_make)
    return Response(
        data,
        media_type=_MEDIA_TYPES[fmt],
        headers={"Content-Disposition": _attachment(filename)},
    )


@app.get("/api/meetings/{meeting_id}/audio")
async def download_audio(meeting_id: str):
    """Both sides of the recording as one MP3."""
    meeting = _require_meeting(meeting_id)
    sources = list(existing_audio(state.storage.notes_dir, meeting_id).values())
    if not sources:
        raise HTTPException(status_code=404, detail="This meeting has no saved audio.")
    handle, name = tempfile.mkstemp(suffix=".mp3")
    os.close(handle)
    target = Path(name)
    try:
        await asyncio.to_thread(mix_to_mp3, sources, target)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
    return FileResponse(
        target,
        media_type="audio/mpeg",
        headers={"Content-Disposition": _attachment(safe_filename(meeting.title, "mp3"))},
        background=BackgroundTask(target.unlink, missing_ok=True),
    )


def _share_payload(meeting_id: str, content: str, lang: str, mode: str) -> dict:
    """Everything a share would send, built one way for both the preview and the sending."""
    meeting, translation, mode = _export_source(meeting_id, content, lang, mode)
    markdown = _build(meeting, content, "md", translation, mode)[0].decode("utf-8")
    plain = _build(meeting, content, "txt", translation, mode)[0].decode("utf-8-sig")
    # Discord shows the title itself
    body = markdown.removeprefix(f"# {meeting.title}\n\n")
    message, attachment = share.discord_message(meeting.title, body)
    digest = hashlib.sha256(json.dumps([meeting.title, markdown]).encode("utf-8")).hexdigest()
    return {
        "title": meeting.title,
        "markdown": markdown,
        "text": plain,
        "body": body,
        "digest": digest,
        "discord": {"message": message, "attachment": attachment},
        "gist": {"filename": safe_filename(meeting.title, "md"), "description": meeting.title},
    }


async def _approved_payload(meeting_id: str, req: ShareRequest) -> dict:
    payload = await asyncio.to_thread(
        _share_payload, meeting_id, req.content, req.lang, req.mode
    )
    if payload["digest"] != req.digest:
        raise HTTPException(
            status_code=409,
            detail="The meeting changed since the preview. Check what will be sent again.",
        )
    return payload


@app.get("/api/meetings/{meeting_id}/share/preview")
async def share_preview(
    meeting_id: str, content: str = "notes", lang: str = "", mode: str = "original"
):
    payload = await asyncio.to_thread(_share_payload, meeting_id, content, lang, mode)
    del payload["body"]
    return payload


def _discord_status() -> dict:
    webhook = state.settings.discord_webhook.strip()
    if not webhook:
        return {"available": False, "reason": "Set a Discord webhook in Settings."}
    try:
        share.validate_discord_webhook(webhook)
    except (share.ShareError, ValueError):
        return {
            "available": False,
            "reason": "The webhook in Settings is not a Discord webhook address.",
        }
    return {"available": True, "reason": ""}


def _github_status() -> dict:
    if share.gh_available(run=state.gh_run):
        return {"available": True, "reason": ""}
    if shutil.which("gh"):
        return {"available": False, "reason": "gh is not signed in (run: gh auth login)."}
    return {"available": False, "reason": "The GitHub CLI (gh) is not installed."}


def _share_log() -> share.ShareLog:
    """Read fresh each time; hold the storage lock while using it."""
    return share.ShareLog(Path(state.storage.notes_dir) / ".echo" / "shares.json")


@app.post("/api/meetings/{meeting_id}/share/discord")
async def share_to_discord(meeting_id: str, req: ShareRequest):
    status = _discord_status()
    if not status["available"]:
        raise HTTPException(status_code=400, detail=status["reason"])
    payload = await _approved_payload(meeting_id, req)
    try:
        await asyncio.to_thread(
            share.share_discord,
            state.settings.discord_webhook.strip(),
            payload["title"],
            payload["body"],
            state.http_client,
        )
    except share.ShareError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    except Exception as exc:
        # Not logged or repeated: the text of the error may hold the webhook address
        raise HTTPException(
            status_code=502, detail=f"Discord request failed ({type(exc).__name__})"
        ) from None
    return {"sent": True}


@app.get("/api/meetings/{meeting_id}/share/gist")
async def list_gists(meeting_id: str):
    """This meeting's links, and which of the two services can be used right now."""
    _require_meeting(meeting_id)
    github = await asyncio.to_thread(_github_status)
    with state.storage.lock:
        links = _share_log().list(meeting_id)
    return {"links": links, "github": github, "discord": _discord_status()}


@app.post("/api/meetings/{meeting_id}/share/gist")
async def share_to_gist(meeting_id: str, req: ShareRequest):
    status = await asyncio.to_thread(_github_status)
    if not status["available"]:
        raise HTTPException(status_code=503, detail=status["reason"])
    payload = await _approved_payload(meeting_id, req)
    try:
        url = await asyncio.to_thread(
            share.create_gist,
            payload["gist"]["filename"],
            payload["markdown"],
            payload["gist"]["description"],
            state.gh_run,
        )
        with state.storage.lock:
            return _share_log().add(url, meeting_id, payload["title"])
    except share.ShareError as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.delete("/api/shares/{gist_id}")
async def delete_share(gist_id: str):
    # Only gists this app made: never any other gist of the signed-in account
    with state.storage.lock:
        known = any(e.get("gist_id") == gist_id for e in _share_log().list())
    if not known:
        raise HTTPException(status_code=404, detail="No such link.")
    try:
        await asyncio.to_thread(share.delete_gist, gist_id, state.gh_run)
    except share.ShareError as exc:
        raise HTTPException(status_code=502, detail=str(exc))
    with state.storage.lock:
        _share_log().remove(gist_id)
    return {"deleted": True}


@app.get("/api/languages")
async def list_languages():
    return translate.LANGUAGES


@app.post("/api/meetings/{meeting_id}/translate")
async def translate_meeting(meeting_id: str, req: TranslateRequest):
    """Translate the lines that have no translation yet. The transcript itself is not touched."""
    if req.target not in translate.LANGUAGES:
        raise HTTPException(status_code=400, detail="Unknown target language.")
    with state.storage.lock:
        meeting = _require_meeting(meeting_id)
        sidecar = Sidecar(state.storage.notes_dir, meeting_id).load()
    if not meeting.transcript:
        raise HTTPException(status_code=400, detail="This meeting has no transcript.")

    stored = (sidecar.get("translations") or {}).get(req.target) or {}
    todo: dict[str, tuple[str, str]] = {}  # text key -> (text, language), each line once
    for seg in meeting.transcript:
        key = translate.text_key(seg.text)
        if key not in stored:
            todo.setdefault(key, (seg.text, seg.lang))

    keys = list(todo)
    finished: dict[str, str] = {}
    failure = ""
    if keys:
        try:
            out = await asyncio.to_thread(
                translate.translate_texts,
                list(todo.values()),
                req.target,
                state.settings.google_api_key.strip(),
                state.http_client,
            )
            finished = dict(zip(keys, out))
        except translate.TranslateError as exc:
            finished = {keys[i]: text for i, text in exc.done.items()}
            failure = str(exc)
    finished = {key: text for key, text in finished.items() if text.strip()}

    with state.storage.lock:
        current = state.storage.get(meeting_id)
        if current is None:
            raise HTTPException(status_code=404, detail="Meeting not found.")
        if finished:
            # Read again, so what the accurate pass or speaker naming wrote meanwhile stays
            file = Sidecar(state.storage.notes_dir, meeting_id)
            data = file.load()
            data.setdefault("translations", {}).setdefault(req.target, {}).update(finished)
            file.save(data)

    if failure:
        raise HTTPException(
            status_code=502,
            detail=f"{failure}. {len(finished)} of {len(keys)} lines were translated and kept; "
            "translate again to finish.",
        )
    return state.meeting_payload(current)


def _exit_soon() -> None:
    time.sleep(0.3)
    state.storage.lock.acquire(timeout=5)  # not in the middle of writing a meeting
    os._exit(0)


def _exit_in_background() -> None:
    threading.Thread(target=_exit_soon, daemon=True).start()


@app.post("/api/system/shutdown")
async def shutdown_server():
    """Cleanly stop any active recording and shut down the background headless server."""
    await state.shutdown()
    _exit_in_background()
    return {"shutting_down": True}


@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket):
    await ws.accept()
    state.ws_clients.add(ws)
    try:
        # Send immediate sync snapshot
        await ws.send_text(
            json.dumps(
                {
                    "type": "init",
                    "recording": state.is_recording,
                    "paused": state.capture.is_paused if state.capture else False,
                    "elapsed": round(state.capture.elapsed_seconds, 1) if state.capture else 0.0,
                    "pending_chunks": state.pending_chunks,
                    "meeting": state.session.snapshot().model_dump() if state.session else None,
                }
            )
        )
        while True:
            await ws.receive_text()
    except Exception:
        pass
    finally:
        state.ws_clients.discard(ws)
