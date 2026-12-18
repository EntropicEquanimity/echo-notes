"""Drive the app's own passes, so the scores describe what a user of the app gets."""
from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from backend import audio_capture, redo
from backend.config import AppSettings
from backend.speakers import Turn, VoiceStore
from backend.transcriber import WhisperTranscriber, allowed_languages
from evals.metrics import Segment

SAMPLE_RATE = 16000
PACKET = SAMPLE_RATE // 10  # about what one capture callback delivers


def settings(device: str) -> AppSettings:
    """The app as installed: nothing is read from, or written to, the owner's config."""
    return AppSettings(whisper_device=device)


def load_transcriber(device: str, model: str) -> WhisperTranscriber:
    """The app falls back to the CPU quietly; an evaluation must not report that as GPU speed."""
    transcriber = WhisperTranscriber()
    transcriber.ensure_loaded(model, device)
    if device == "cuda" and transcriber.status["device"] != "cuda":
        raise RuntimeError(
            "CUDA was asked for, but Whisper loaded on the CPU. Check the NVIDIA driver and the "
            "nvidia-cublas-cu12 and nvidia-cudnn-cu12 packages, or pass --device cpu."
        )
    return transcriber


class _AudioClock:
    """Stands in for the time module of audio_capture, so pauses are judged in audio time."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now


@contextmanager
def _audio_time():
    clock = _AudioClock()
    real = audio_capture.time
    audio_capture.time = clock
    try:
        yield clock
    finally:
        audio_capture.time = real


def live_pass(audio: np.ndarray, transcriber, cfg: AppSettings) -> str:
    """The rough transcript a recording shows: the app's chunker, then one quick decode per chunk."""
    chunker = audio_capture._StreamChunker(
        "system", "System Audio", cfg.vad_threshold, cfg.silence_duration, cfg.max_chunk_duration
    )
    chunks = []
    with _audio_time() as clock:
        for start in range(0, len(audio), PACKET):
            packet = audio[start : start + PACKET]
            clock.now = (start + len(packet)) / SAMPLE_RATE
            chunks += [chunker.push_audio(packet, clock.now), chunker.tick()]
        chunks.append(chunker.flush())

    texts = []
    for chunk in filter(None, chunks):
        text, _ = transcriber.transcribe_block(
            chunk.audio,
            allowed=allowed_languages(cfg.whisper_language, cfg.spoken_languages),
            script=cfg.chinese_script,
            model_name=cfg.whisper_model,
            device_pref=cfg.whisper_device,
        )
        if text:
            texts.append(text)
    return " ".join(texts)


def careful_pass(wav: Path, transcriber, speakers, cfg: AppSettings, work: Path) -> str:
    """The transcript after a meeting ends: the app's redo of the saved audio."""
    segments, _, _ = redo._transcribe_audio(
        {"system": Path(wav)},
        transcriber,
        speakers,
        VoiceStore(Path(work) / "empty-speakers.json"),
        threading.Lock(),
        cfg,
        lambda stage, value: None,
        {},
    )
    return " ".join(s.text for s in sorted(segments, key=lambda s: s.timestamp))


def diarize(audio: np.ndarray, speakers) -> list[Turn]:
    """A long meeting takes minutes, so say how far it has got."""
    shown = 0

    def on_progress(fraction: float) -> None:
        nonlocal shown
        if int(fraction * 10) > shown:
            shown = int(fraction * 10)
            print(f"  speakers {shown * 10}%", flush=True)

    return speakers.diarize(audio, on_progress)


class CachedTurns:
    """Speakers that were already told apart, so enrolling and testing do not repeat the slow part."""

    def __init__(self, turns: list[Turn], speakers) -> None:
        self._turns = turns
        self.embed = speakers.embed

    def available(self) -> bool:
        return True

    def diarize(self, audio, on_progress=None) -> list[Turn]:
        return list(self._turns)


def label_meeting(
    audio: np.ndarray, turns: list[Turn], transcriber, speakers, store: VoiceStore
) -> tuple[list[Segment], dict[str, list[float]], dict[str, str]]:
    """Who the app says is speaking: (pieces, voice per label, suggested name per label)."""
    return redo._split_channel(
        "system",
        audio,
        transcriber,
        CachedTurns(turns, speakers),
        store,
        threading.Lock(),
        1,
        lambda fraction: None,
        None,
    )
