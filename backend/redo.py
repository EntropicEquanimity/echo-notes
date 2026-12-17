"""The accurate pass: redo a meeting's transcript from its saved audio and name the speakers."""
from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from .speakers import (
    Interrupted,
    Turn,
    assign_labels,
    cluster_embeddings,
    fit_to_count,
    merge_turns,
)
from .storage import Sidecar, TranscriptSegment, safe_id
from .transcriber import allowed_languages

logger = logging.getLogger("echo_notes.redo")

SAMPLE_RATE = 16000
DEFAULT_SPEAKERS = {"system": "System Audio", "mic": "You", "file": "Audio"}  # one per channel
PAD_SECONDS = 0.2
MAX_TURN_SECONDS = 28.0  # longer turns are split at pauses, so the language can change inside them
PROMPT_CHARS = 200
_FINAL_STAGES = ("done", "failed")
SPEAKERS_SHARE = 0.5  # of the progress bar; telling speakers apart is the slow half

Progress = Callable[[str, float], None]


def audio_path(notes_dir: str | Path, meeting_id: str, channel: str) -> Path:
    return Path(notes_dir) / "audio" / f"{safe_id(meeting_id)}-{channel}.wav"


def existing_audio(notes_dir: str | Path, meeting_id: str) -> dict[str, Path]:
    paths = {c: audio_path(notes_dir, meeting_id, c) for c in DEFAULT_SPEAKERS}
    return {c: p for c, p in paths.items() if p.exists()}


def delete_audio(notes_dir: str | Path, meeting_id: str) -> None:
    for path in existing_audio(notes_dir, meeting_id).values():
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not delete %s", path, exc_info=True)


def set_redo_state(notes_dir: str | Path, meeting_id: str, state: str, error: str = "") -> None:
    """Record where a meeting's accurate pass stands. The caller holds the storage lock."""
    sidecar = Sidecar(notes_dir, meeting_id)
    data = sidecar.load()
    data["redo"] = {"state": state, "error": error}
    sidecar.save(data)


def _split_channel(
    channel, audio, transcriber, speakers, store, lock, first_number, on_progress, count=None
):
    """Cut one channel into (start, end, speaker) pieces, plus its voices and name suggestions."""
    if not speakers.available():
        turns = []
    elif count == 1:  # one person: nothing to tell apart, so skip the slow part
        turns = [
            Turn(s / SAMPLE_RATE, e / SAMPLE_RATE, 0) for s, e in transcriber._speech_blocks(audio)
        ]
    else:
        turns = speakers.diarize(audio, on_progress)
        if count:
            turns = fit_to_count(audio, turns, speakers.embed, count)
    if not turns:
        name = DEFAULT_SPEAKERS[channel]
        blocks = transcriber._speech_blocks(audio)
        return [(s / SAMPLE_RATE, e / SAMPLE_RATE, name) for s, e in blocks], {}, {}

    turns = merge_turns(turns)
    embeddings = cluster_embeddings(audio, turns, speakers.embed)
    # A voice heard only briefly has no embedding but still needs a label
    clusters = {t.cluster: embeddings.get(t.cluster, []) for t in turns}
    with lock:
        labels = assign_labels(channel, clusters, store, first_number)

    pieces = []
    for turn in turns:
        name = labels[turn.cluster].name
        if turn.end - turn.start <= MAX_TURN_SECONDS:
            pieces.append((turn.start, turn.end, name))
            continue
        inside = audio[int(turn.start * SAMPLE_RATE) : int(turn.end * SAMPLE_RATE)]
        pieces.extend(
            (turn.start + s / SAMPLE_RATE, turn.start + e / SAMPLE_RATE, name)
            for s, e in transcriber._speech_blocks(inside)
        )
    voices = {labels[cluster].name: emb for cluster, emb in embeddings.items()}
    suggestions = {label.name: label.suggestion for label in labels.values() if label.suggestion}
    return pieces, voices, suggestions


def _transcribe_audio(audio_files, transcriber, speakers, store, lock, settings, progress, people):
    """New transcript segments for every channel, with the voices and suggestions found."""
    channels = []
    voices: dict = {}
    suggestions: dict = {}
    numbered = 0
    for index, (channel, path) in enumerate(audio_files.items()):
        def on_progress(fraction, index=index):
            progress("speakers", SPEAKERS_SHARE * (index + fraction) / len(audio_files))

        on_progress(0.0)
        audio, _ = transcriber._decode_audio_file_16k(str(path))
        pieces, found, suggested = _split_channel(
            channel,
            audio,
            transcriber,
            speakers,
            store,
            lock,
            numbered + 1,
            on_progress,
            people.get(channel),
        )
        numbered += len({name for _, _, name in pieces if name.startswith("Speaker ")})
        channels.append((channel, audio, pieces))
        voices.update(found)
        suggestions.update(suggested)

    total = sum(len(pieces) for _, _, pieces in channels)
    done = 0
    segments: list[TranscriptSegment] = []
    allowed = allowed_languages(settings.whisper_language, settings.spoken_languages)
    for channel, audio, pieces in channels:
        previous = ""
        for start, end, name in pieces:
            progress("transcribing", SPEAKERS_SHARE + (1 - SPEAKERS_SHARE) * done / total)
            done += 1
            first = max(0, int((start - PAD_SECONDS) * SAMPLE_RATE))
            last = int((end + PAD_SECONDS) * SAMPLE_RATE)
            text, lang = transcriber.transcribe_block(
                audio[first:last],
                allowed=allowed,
                script=settings.chinese_script,
                model_name=settings.whisper_model,
                device_pref=settings.whisper_device,
                prompt=previous,  # ignored by the transcriber if it is in another language
                accurate=True,
            )
            if text:
                segments.append(
                    TranscriptSegment(
                        timestamp=round(start, 2),
                        source=channel,
                        speaker=name,
                        text=text,
                        lang=lang,
                    )
                )
                previous = text[-PROMPT_CHARS:]
            time.sleep(0.01)  # let a running recording's live transcription take the model
    return segments, voices, suggestions


def run_redo(
    meeting_id: str,
    storage,
    transcriber,
    speakers,
    store,
    settings,
    progress: Progress,
) -> None:
    """Replace a meeting's rough transcript. Failures are recorded, and leave the audio in place."""
    notes_dir = storage.notes_dir
    with storage.lock:
        if storage.get(meeting_id) is None:
            return
        set_redo_state(notes_dir, meeting_id, "pending")

    try:
        audio_files = existing_audio(notes_dir, meeting_id)
        if not audio_files:
            raise RuntimeError("No saved audio for this meeting.")
        with storage.lock:
            people = Sidecar(notes_dir, meeting_id).load().get("people") or {}
        segments, voices, suggestions = _transcribe_audio(
            audio_files, transcriber, speakers, store, storage.lock, settings, progress, people
        )

        with storage.lock:
            # Read again: the meeting may have been edited or deleted in the meantime
            meeting = storage.get(meeting_id)
            if meeting is None:
                return
            redone = {s.source for s in segments}
            # A channel that came back empty keeps its rough lines, and then its audio too
            kept = [s for s in meeting.transcript if s.source not in redone]
            keep_audio = settings.save_audio or any(s.source in audio_files for s in kept)
            meeting.transcript = sorted(kept + segments, key=lambda s: s.timestamp)
            if not keep_audio:
                meeting.audio_file = None
            storage.save(meeting)

            sidecar = Sidecar(notes_dir, meeting_id)
            data = sidecar.load()
            data["redo"] = {"state": "done", "error": ""}
            if segments:
                data["voices"] = voices
                data["suggestions"] = suggestions
                data.pop("taught", None)
            sidecar.save(data)

        if not keep_audio:
            delete_audio(notes_dir, meeting_id)
    except Interrupted:
        logger.info("The accurate pass for %s resumes at the next launch.", meeting_id)
        return
    except Exception as exc:
        logger.exception("Accurate pass failed for %s", meeting_id)
        with storage.lock:
            if storage.get(meeting_id) is None:
                return
            set_redo_state(notes_dir, meeting_id, "failed", str(exc) or type(exc).__name__)
        progress("failed", 1.0)
        return
    progress("done", 1.0)


class RedoQueue:
    """Runs accurate passes one at a time on a single worker thread."""

    def __init__(
        self,
        storage,
        transcriber,
        speakers,
        get_store: Callable,
        get_settings: Callable,
        notify: Optional[Callable[[str, str, float], None]] = None,
        on_idle: Optional[Callable[[], None]] = None,
    ) -> None:
        self._storage = storage
        self._transcriber = transcriber
        self._speakers = speakers
        self._get_store = get_store
        self._get_settings = get_settings
        self._notify = notify or (lambda *_: None)
        self._on_idle = on_idle or (lambda: None)
        self._jobs: queue.Queue[str] = queue.Queue()
        self._ids: set[str] = set()  # queued or running
        self._removed: set[str] = set()
        self._unfinished = 0
        self._changed = threading.Condition()
        self._thread: Optional[threading.Thread] = None
        self._stopping = threading.Event()

    def stop(self) -> None:
        """Closing: the running pass ends at its next step, and all unfinished ones stay pending."""
        self._stopping.set()

    def add(self, meeting_id: str) -> bool:
        """Queue a meeting; False if there is no such meeting."""
        with self._changed:
            if meeting_id in self._ids:
                return True
        with self._storage.lock:
            if self._storage.get(meeting_id) is None:
                return False
            set_redo_state(self._storage.notes_dir, meeting_id, "pending")
        self._notify(meeting_id, "queued", 0.0)
        with self._changed:
            if meeting_id not in self._ids:
                self._ids.add(meeting_id)
                self._unfinished += 1
                self._jobs.put(meeting_id)
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, name="redo-worker", daemon=True)
                self._thread.start()
        return True

    def resume_pending(self) -> list[str]:
        """Queue the passes that a closed app left unfinished."""
        notes_dir = self._storage.notes_dir
        resumed = []
        for path in sorted((Path(notes_dir) / ".echo").glob("*.json")):
            with self._storage.lock:
                redo = Sidecar(notes_dir, path.stem).load().get("redo") or {}
            if redo.get("state") == "pending" and self.add(path.stem):
                resumed.append(path.stem)
        return resumed

    def forget(self, meeting_id: str) -> None:
        """The meeting was deleted: remove whatever its running pass still holds open."""
        with self._changed:
            if meeting_id in self._ids:
                self._removed.add(meeting_id)

    def is_idle(self) -> bool:
        with self._changed:
            return not self._ids

    def wait_idle(self, timeout: Optional[float] = None) -> bool:
        with self._changed:
            return self._changed.wait_for(lambda: self._unfinished == 0, timeout)

    def _work(self) -> None:
        while True:
            self._run(self._jobs.get())

    def _run(self, meeting_id: str) -> None:
        final: list[tuple[str, float]] = []

        def _progress(stage: str, value: float) -> None:
            if self._stopping.is_set() and stage not in _FINAL_STAGES:
                raise Interrupted()
            if stage in _FINAL_STAGES:
                final.append((stage, value))
            else:
                self._notify(meeting_id, stage, value)

        try:
            if not self._stopping.is_set():
                run_redo(
                    meeting_id,
                    self._storage,
                    self._transcriber,
                    self._speakers,
                    self._get_store(),
                    self._get_settings(),
                    _progress,
                )
        except Exception:
            logger.exception("Accurate pass crashed for %s", meeting_id)

        with self._changed:
            self._ids.discard(meeting_id)
            removed = meeting_id in self._removed
            self._removed.discard(meeting_id)
            idle = not self._ids and not self._stopping.is_set()
        try:
            if removed:
                delete_audio(self._storage.notes_dir, meeting_id)
            if idle:
                self._on_idle()
            # Announced last, so whatever reacts to it finds the queue already idle
            for stage, value in final:
                self._notify(meeting_id, stage, value)
        except Exception:
            logger.exception("Could not finish up the accurate pass for %s", meeting_id)
        finally:
            with self._changed:
                self._unfinished -= 1
                self._changed.notify_all()
