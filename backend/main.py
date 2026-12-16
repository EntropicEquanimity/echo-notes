from __future__ import annotations

import asyncio
import json
import logging
import os
import queue
import subprocess
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .audio_capture import AudioChunk, DualAudioCapture, list_audio_devices
from .config import PROJECT_ROOT, AppSettings, load_settings, save_settings
from .storage import (
    MarkdownStorage,
    MeetingRecord,
    TranscriptSegment,
    generate_meeting_id,
)
from .summarizer import NOTE_TEMPLATES, OllamaSummarizer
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

FRONTEND_DIR = PROJECT_ROOT / "frontend"

app = FastAPI(title="Echo Notes", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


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
    model: Optional[str] = None
    custom_instructions: str = ""
    auto_title: bool = False


class AskRequest(BaseModel):
    question: str
    model: Optional[str] = None


class TranscriptImportRequest(BaseModel):
    title: str = "Imported Transcript"
    transcript_text: str
    template: str = "meeting"


class AppState:
    def __init__(self) -> None:
        self.settings: AppSettings = load_settings()
        self.storage = MarkdownStorage(self.settings.notes_dir)
        self.transcriber = WhisperTranscriber()
        self.summarizer = OllamaSummarizer(self.settings.ollama_url)

        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.ws_clients: set[WebSocket] = set()

        # Live recording state
        self.is_recording: bool = False
        self.capture: Optional[DualAudioCapture] = None
        self.current_meeting: Optional[MeetingRecord] = None
        self.chunk_queue: queue.Queue[Optional[AudioChunk]] = queue.Queue()
        self.transcribe_thread: Optional[threading.Thread] = None
        self.pending_chunks: int = 0
        self.recording_warnings: list[str] = []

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

    def _transcribe_worker(self) -> None:
        while True:
            chunk = self.chunk_queue.get()
            if chunk is None:
                self.chunk_queue.task_done()
                break
            try:
                self.broadcast_threadsafe(
                    {"type": "transcribing", "pending": self.pending_chunks}
                )
                text, lang = self.transcriber.transcribe_block(
                    chunk.audio,
                    allowed=allowed_languages(
                        self.settings.whisper_language, self.settings.spoken_languages
                    ),
                    script=self.settings.chinese_script,
                    model_name=self.settings.whisper_model,
                    device_pref=self.settings.whisper_device,
                )
                if text and self.current_meeting is not None:
                    seg = TranscriptSegment(
                        timestamp=chunk.timestamp,
                        source=chunk.source,
                        speaker=chunk.speaker,
                        text=text,
                        lang=lang,
                    )
                    self.current_meeting.transcript.append(seg)
                    self.current_meeting.transcript.sort(key=lambda s: s.timestamp)
                    self.broadcast_threadsafe(
                        {"type": "segment", "segment": seg.model_dump()}
                    )
            except Exception as exc:
                logger.exception("Chunk transcription failed: %s", exc)
                self.broadcast_threadsafe(
                    {"type": "warning", "message": f"Transcription error: {exc}"}
                )
            finally:
                self.pending_chunks = max(0, self.pending_chunks - 1)
                self.broadcast_threadsafe(
                    {"type": "transcribing", "pending": self.pending_chunks}
                )
                self.chunk_queue.task_done()


state = AppState()


@app.on_event("startup")
async def on_startup() -> None:
    state.loop = asyncio.get_running_loop()
    # Try auto-connecting / starting Ollama in background so it's ready right away
    async def _init_services():
        ollama_status = await state.summarizer.ensure_running()
        if ollama_status["connected"] and ollama_status["models"]:
            if state.settings.ollama_model not in ollama_status["models"]:
                state.settings.ollama_model = ollama_status["models"][0]
                save_settings(state.settings)

    asyncio.create_task(_init_services())


@app.get("/")
async def serve_index():
    return FileResponse(FRONTEND_DIR / "index.html")


app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/api/health")
async def get_health():
    ollama = await state.summarizer.check_status()
    return {
        "status": "ok",
        "recording": state.is_recording,
        "paused": state.capture.is_paused if state.capture else False,
        "whisper": state.transcriber.status,
        "ollama": ollama,
        "notes_dir": state.settings.notes_dir,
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
    state.settings = save_settings(new_settings)
    state.storage.set_notes_dir(state.settings.notes_dir)
    state.summarizer.set_base_url(state.settings.ollama_url)
    return state.settings.model_dump()


@app.post("/api/ollama/start")
async def start_ollama():
    return await state.summarizer.ensure_running()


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
        "meeting": state.current_meeting.model_dump() if state.current_meeting else None,
    }


@app.post("/api/recording/start")
async def start_recording(req: RecordingStartRequest):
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

    audio_paths: Optional[dict[str, Path]] = None
    if state.settings.save_audio:
        audio_dir = Path(state.settings.notes_dir) / "audio"
        audio_paths = {
            source: audio_dir / f"{meeting_id}-{source}.wav" for source in ("system", "mic")
        }

    state.current_meeting = MeetingRecord(
        id=meeting_id,
        title=title,
        created_at=now.isoformat(timespec="seconds"),
        duration_seconds=0.0,
        template=template,
        model=state.settings.ollama_model,
        whisper_model=state.settings.whisper_model,
        sources=[],
    )

    # Clear queue and start transcriber worker thread
    state.chunk_queue = queue.Queue()
    state.pending_chunks = 0
    state.transcribe_thread = threading.Thread(
        target=state._transcribe_worker, name="whisper-worker", daemon=True
    )
    state.transcribe_thread.start()

    # Preload Whisper in background so first chunk transcribes immediately
    threading.Thread(
        target=lambda: state.transcriber.ensure_loaded(
            state.settings.whisper_model, state.settings.whisper_device
        ),
        daemon=True,
    ).start()

    def _on_chunk(chunk: AudioChunk):
        state.pending_chunks += 1
        state.chunk_queue.put(chunk)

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
        state.chunk_queue.put(None)
        state.current_meeting = None
        raise HTTPException(status_code=500, detail=str(exc))

    state.capture = capture
    state.is_recording = True
    state.recording_warnings = list(capture.warnings)
    state.current_meeting.sources = list(capture.active_sources)
    if audio_paths:
        state.current_meeting.audio_file = str(audio_paths[capture.active_sources[0]])

    await state.broadcast(
        {
            "type": "status",
            "recording": True,
            "paused": False,
            "meeting": state.current_meeting.model_dump(),
            "warnings": state.recording_warnings,
        }
    )
    return {
        "recording": True,
        "meeting": state.current_meeting.model_dump(),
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

    capture = state.capture
    state.capture = None
    state.is_recording = False

    duration = await asyncio.to_thread(capture.stop)
    state.current_meeting.duration_seconds = duration

    # Wait for remaining queued audio chunks to finish transcribing
    state.chunk_queue.put(None)
    if state.transcribe_thread and state.transcribe_thread.is_alive():
        await asyncio.to_thread(state.transcribe_thread.join, 45.0)

    # Free Whisper GPU VRAM so local Ollama gets full GPU acceleration for summarization
    state.transcriber.unload()

    meeting = state.storage.save(state.current_meeting)
    state.current_meeting = None

    await state.broadcast(
        {
            "type": "status",
            "recording": False,
            "paused": False,
            "saved_meeting_id": meeting.id,
        }
    )
    return meeting.model_dump()


@app.get("/api/meetings")
async def list_meetings(q: str = ""):
    return [m.model_dump() for m in state.storage.list_meetings(query=q)]


@app.get("/api/meetings/{meeting_id}")
async def get_meeting(meeting_id: str):
    rec = state.storage.get(meeting_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Meeting not found.")
    return rec.model_dump()


@app.put("/api/meetings/{meeting_id}")
async def update_meeting(meeting_id: str, req: MeetingUpdateRequest):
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
    return saved.model_dump()


@app.delete("/api/meetings/{meeting_id}")
async def delete_meeting(meeting_id: str):
    ok = state.storage.delete(meeting_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Meeting not found.")
    return {"deleted": True}


@app.post("/api/meetings/{meeting_id}/summarize")
async def summarize_meeting(meeting_id: str, req: SummarizeRequest):
    rec = state.storage.get(meeting_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    # Ensure Whisper isn't holding GPU VRAM while Ollama summarizes
    if not state.is_recording:
        state.transcriber.unload()

    ollama_status = await state.summarizer.ensure_running()
    if not ollama_status["connected"]:
        raise HTTPException(
            status_code=503,
            detail="Local Ollama server is not running. Start Ollama and try again.",
        )

    model = req.model or state.settings.ollama_model
    if ollama_status["models"] and model not in ollama_status["models"]:
        model = ollama_status["models"][0]

    template_id = req.template or rec.template or state.settings.default_template

    async def _event_stream():
        full_notes: list[str] = []
        try:
            # Optional smart title generation when title is still default timestamp
            if req.auto_title and rec.title.startswith("Meeting —") and rec.transcript:
                transcript_text = state.summarizer.format_transcript_for_llm(rec.transcript)
                new_title = await state.summarizer.generate_title(
                    model, transcript_text, fallback=rec.title
                )
                if new_title and new_title != rec.title:
                    rec.title = new_title
                    yield f"data: {json.dumps({'type': 'title', 'title': new_title})}\n\n"

            async for token in state.summarizer.stream_notes(
                model=model,
                segments=rec.transcript,
                template_id=template_id,
                jottings=rec.jottings,
                custom_instructions=req.custom_instructions,
            ):
                full_notes.append(token)
                yield f"data: {json.dumps({'type': 'token', 'token': token})}\n\n"

            rec.notes = "".join(full_notes).strip()
            rec.template = template_id
            rec.model = model
            saved = state.storage.save(rec)
            yield f"data: {json.dumps({'type': 'done', 'meeting': saved.model_dump()})}\n\n"
        except Exception as exc:
            logger.exception("Summarization stream error")
            yield f"data: {json.dumps({'type': 'error', 'error': str(exc)})}\n\n"

    return StreamingResponse(_event_stream(), media_type="text/event-stream")


@app.post("/api/meetings/{meeting_id}/ask")
async def ask_meeting(meeting_id: str, req: AskRequest):
    rec = state.storage.get(meeting_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Meeting not found.")

    # Ensure Whisper isn't holding GPU VRAM while Ollama summarizes
    if not state.is_recording:
        state.transcriber.unload()

    ollama_status = await state.summarizer.ensure_running()
    if not ollama_status["connected"]:
        raise HTTPException(status_code=503, detail="Local Ollama server is not running.")

    model = req.model or state.settings.ollama_model
    if ollama_status["models"] and model not in ollama_status["models"]:
        model = ollama_status["models"][0]

    async def _event_stream():
        try:
            async for token in state.summarizer.stream_answer(
                model=model,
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
        segments_raw, duration = await asyncio.to_thread(
            state.transcriber.transcribe_audio_file,
            tmp_path,
            state.settings.whisper_model,
            state.settings.whisper_device,
            state.settings.whisper_language,
            allowed=state.settings.spoken_languages,
            script=state.settings.chinese_script,
        )
    finally:
        if not state.is_recording:
            state.transcriber.unload()
        try:
            os.unlink(tmp_path)
        except Exception:
            pass

    now = datetime.now()
    stem = Path(file.filename or "Imported Audio").stem.replace("_", " ").replace("-", " ").strip()
    rec = MeetingRecord(
        id=generate_meeting_id(),
        title=stem or f"Imported Audio — {now.strftime('%b %d')}",
        created_at=now.isoformat(timespec="seconds"),
        duration_seconds=round(duration, 1),
        template=template,
        model=state.settings.ollama_model,
        whisper_model=state.settings.whisper_model,
        sources=["file"],
        transcript=[TranscriptSegment(**s) for s in segments_raw],
    )
    saved = state.storage.save(rec)
    return saved.model_dump()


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
        model=state.settings.ollama_model,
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


@app.post("/api/system/shutdown")
async def shutdown_server():
    """Cleanly stop any active recording and shut down the background headless server."""
    if state.is_recording and state.capture:
        try:
            state.capture.stop()
        except Exception:
            pass
    state.transcriber.unload()

    def _exit_soon():
        import time

        time.sleep(0.3)
        os._exit(0)

    threading.Thread(target=_exit_soon, daemon=True).start()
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
                    "meeting": state.current_meeting.model_dump() if state.current_meeting else None,
                }
            )
        )
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        state.ws_clients.discard(ws)
    except Exception:
        state.ws_clients.discard(ws)
