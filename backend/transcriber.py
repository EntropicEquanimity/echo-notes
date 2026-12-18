from __future__ import annotations

import logging
import os
import re
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Optional

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np

from . import model_download
from .model_download import DownloadState

logger = logging.getLogger("echo_notes.transcriber")

# Common Whisper hallucinations on low-energy noise or trailing silence
_HALLUCINATION_PHRASES = {
    "thank you",
    "thank you.",
    "thanks for watching",
    "thanks for watching.",
    "thanks for watching!",
    "thank you for watching",
    "thank you for watching.",
    "thank you for watching!",
    "please subscribe",
    "subscribe",
    "you",
    "bye",
    "bye.",
    "...",
    ".",
    "subtitles by the amara.org community",
}

AVAILABLE_WHISPER_MODELS = [
    {"id": "tiny.en", "name": "Tiny (English)", "size": "~75 MB", "speed": "Fastest"},
    {"id": "base.en", "name": "Base (English)", "size": "~145 MB", "speed": "Very fast"},
    {"id": "small.en", "name": "Small (English)", "size": "~485 MB", "speed": "Fast & accurate"},
    {"id": "medium.en", "name": "Medium (English)", "size": "~1.5 GB", "speed": "High accuracy"},
    {"id": "small", "name": "Small (Multilingual)", "size": "~485 MB", "speed": "Fast, 99 languages"},
    {"id": "medium", "name": "Medium (Multilingual)", "size": "~1.5 GB", "speed": "High accuracy, multilingual"},
    {"id": "large-v3-turbo", "name": "Large v3 Turbo (Multilingual) — Recommended", "size": "~1.6 GB", "speed": "Best accuracy (GPU)"},
]


_DEFAULT_LANGUAGES = ["en", "tl", "zh"]
_OPENCC_CONFIGS = {"traditional": "s2tw", "simplified": "tw2s"}
_MAX_BLOCK_SECONDS = 14

# Frequent words that tell Tagalog and English prompts apart
_TAGALOG_WORDS = frozenset(
    "ang ng mga sa na ako ikaw ka po opo naman lang hindi ito yung iyong kung pero kasi "
    "siya kami tayo namin natin din rin ba ay".split()
)
_ENGLISH_WORDS = frozenset(
    "the and is are to of you that it we this for have with was i a in on be our will".split()
)


def pick_language(probs: list[tuple[str, float]], allowed: list[str]) -> str:
    """The most likely language among `allowed` (any language if `allowed` is empty)."""
    candidates = [p for p in probs if not allowed or p[0] in allowed]
    if candidates:
        return max(candidates, key=lambda p: p[1])[0]
    return allowed[0] if allowed else "en"


def allowed_languages(language: str, spoken: Optional[list[str]] = None) -> list[str]:
    """A fixed language setting wins over the list of spoken languages."""
    if language and language != "auto":
        return [language]
    return list(_DEFAULT_LANGUAGES if spoken is None else spoken)


@lru_cache(maxsize=None)
def _opencc(conversion: str):
    from opencc import OpenCC

    return OpenCC(conversion)


def to_script(text: str, lang: str, script: str) -> str:
    """Write Chinese text in the chosen characters; other languages are left alone."""
    conversion = _OPENCC_CONFIGS.get(script)
    if lang != "zh" or conversion is None:
        return text
    return _opencc(conversion).convert(text)


def _text_language(text: str) -> str:
    """Rough language of a piece of text; "" when unsure."""
    if re.search(r"[\u3040-\u30ff]", text):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", text):
        return "ko"
    if re.search(r"[\u3400-\u9fff]", text):
        return "zh"
    words = re.findall(r"[a-z]+", text.lower())
    tagalog = sum(w in _TAGALOG_WORDS for w in words)
    english = sum(w in _ENGLISH_WORDS for w in words)
    if tagalog > english:
        return "tl"
    if english > tagalog:
        return "en"
    return ""


def _register_nvidia_dll_paths() -> list[str]:
    """Add pip-installed NVIDIA cuBLAS/cuDNN DLL folders to Windows DLL search path."""
    added: list[str] = []
    if sys.platform != "win32":
        return added

    site_packages_candidates = [
        Path(sys.prefix) / "Lib" / "site-packages",
    ]
    for sp in site_packages_candidates:
        nvidia_dir = sp / "nvidia"
        if not nvidia_dir.exists():
            continue
        for sub in ("cublas", "cudnn", "cuda_runtime"):
            bin_dir = nvidia_dir / sub / "bin"
            if bin_dir.exists():
                try:
                    os.add_dll_directory(str(bin_dir))
                    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
                    added.append(str(bin_dir))
                except Exception as exc:
                    logger.debug("Could not add DLL dir %s: %s", bin_dir, exc)
    return added


_register_nvidia_dll_paths()


class WhisperTranscriber:
    def __init__(self) -> None:
        # Reentrant, so loading and decoding happen under one hold and unload() cannot come between
        self._lock = threading.RLock()
        self._model = None
        self._model_name: Optional[str] = None
        self._device_used: str = "unloaded"
        self._device_pref: str = ""
        self._compute_type_used: str = ""
        self._loading: bool = False
        self._last_error: Optional[str] = None
        self._download = DownloadState()

    @property
    def status(self) -> dict:
        return {
            "loaded": self._model is not None,
            "loading": self._loading,
            "model": self._model_name,
            "device": self._device_used,
            "compute_type": self._compute_type_used,
            "cuda_available": self.is_cuda_available(),
            "error": self._last_error,
            "download": self._download.snapshot(),
        }

    @staticmethod
    def is_cuda_available() -> bool:
        try:
            import ctranslate2

            return ctranslate2.get_cuda_device_count() > 0
        except Exception:
            return False

    def ensure_downloaded(self, model_name: str) -> str:
        """Make sure the model is on this PC; returns what to hand to WhisperModel.

        First launch: fetch the model ourselves so the UI can show progress. A model that is
        already cached is loaded by name exactly as before.
        """
        with self._lock:
            if model_download.is_cached(model_name):
                self._download.error = None  # an old failure no longer applies
                return model_name
            logger.info("Whisper '%s' is not on this PC yet, downloading it...", model_name)
            return model_download.download(model_name, self._download)

    def ensure_loaded(self, model_name: str = "large-v3-turbo", device_pref: str = "auto") -> None:
        with self._lock:
            if (
                self._model is not None
                and self._model_name == model_name
                and device_pref in ("auto", self._device_used, self._device_pref)
            ):
                return

            self._device_pref = device_pref
            self._loading = True
            self._last_error = None
            try:
                from faster_whisper import WhisperModel

                model_ref = self.ensure_downloaded(model_name)

                use_cuda = False
                if device_pref == "cuda":
                    use_cuda = self.is_cuda_available()
                elif device_pref == "auto":
                    use_cuda = self.is_cuda_available()

                if use_cuda:
                    try:
                        logger.info("Loading Whisper '%s' on CUDA (int8_float16)...", model_name)
                        model = WhisperModel(
                            model_ref,
                            device="cuda",
                            compute_type="int8_float16",
                        )
                        # Quick warmup test to verify cuBLAS/cuDNN DLLs actually load
                        dummy = np.zeros(16000, dtype=np.float32)
                        segs, _ = model.transcribe(dummy, beam_size=1, vad_filter=False)
                        list(segs)
                        self._model = model
                        self._model_name = model_name
                        self._device_used = "cuda"
                        self._compute_type_used = "int8_float16"
                        logger.info("Whisper '%s' ready on CUDA!", model_name)
                        return
                    except Exception as cuda_exc:
                        logger.warning(
                            "CUDA Whisper init failed (%s), falling back to CPU int8",
                            cuda_exc,
                        )

                logger.info("Loading Whisper '%s' on CPU (int8)...", model_name)
                model = WhisperModel(
                    model_ref,
                    device="cpu",
                    compute_type="int8",
                )
                self._model = model
                self._model_name = model_name
                self._device_used = "cpu"
                self._compute_type_used = "int8"
                logger.info("Whisper '%s' ready on CPU!", model_name)
            except Exception as exc:
                self._last_error = str(exc)
                logger.exception("Failed to load Whisper model '%s'", model_name)
                raise
            finally:
                self._loading = False

    def unload(self) -> None:
        """Release Whisper model from GPU/CPU memory."""
        with self._lock:
            if self._model is not None:
                import gc

                self._model = None
                self._device_used = "unloaded"
                self._compute_type_used = ""
                gc.collect()
                logger.info("Unloaded Whisper model to free GPU/CPU memory.")

    def transcribe_block(
        self,
        audio_16k: np.ndarray,
        *,
        allowed: list[str],
        script: str,
        model_name: str,
        device_pref: str,
        prompt: str = "",
        accurate: bool = False,
    ) -> tuple[str, str]:
        """Transcribe one block of 16kHz mono float32 audio, returning (text, lang).

        The language is detected per block and limited to `allowed`; speech is never translated.
        """
        if audio_16k.size < 3200:  # < 0.2s
            return "", ""

        with self._lock:
            self.ensure_loaded(model_name, device_pref)
            assert self._model is not None
            if model_name.endswith(".en"):
                lang = "en"
            elif len(allowed) == 1:
                lang = allowed[0]
            else:
                _, _, probs = self._model.detect_language(audio_16k)
                lang = pick_language(probs, allowed)

            beam_size = 5 if accurate else 2
            segments, _ = self._model.transcribe(
                audio_16k,
                language=lang,
                task="transcribe",
                beam_size=beam_size,
                best_of=beam_size,
                temperature=[0.0, 0.2, 0.4, 0.6],
                compression_ratio_threshold=2.4,
                condition_on_previous_text=False,
                # A prompt in another language pulls the output towards that language
                initial_prompt=prompt if prompt and _text_language(prompt) == lang else None,
                vad_filter=True,
                vad_parameters={
                    "min_silence_duration_ms": 450,
                    "speech_pad_ms": 200,
                    "threshold": 0.45,
                },
            )
            max_no_speech = 0.8 if accurate else 0.72
            pieces: list[str] = []
            for seg in segments:
                text = seg.text.strip()
                if not text:
                    continue
                if seg.no_speech_prob > max_no_speech:
                    continue
                if text.lower() in _HALLUCINATION_PHRASES and seg.no_speech_prob > 0.35:
                    continue
                pieces.append(text)

        result = ("" if lang in ("zh", "ja") else " ").join(pieces).strip()
        if result.lower() in _HALLUCINATION_PHRASES and len(audio_16k) < 16000 * 2:
            return "", lang
        return to_script(result, lang, script), lang

    def transcribe_chunk(
        self,
        audio_16k: np.ndarray,
        model_name: str = "large-v3-turbo",
        device_pref: str = "auto",
        language: str = "auto",
        *,
        allowed: Optional[list[str]] = None,
        script: str = "traditional",
    ) -> str:
        """Transcribe a 16kHz mono float32 numpy array into clean text."""
        text, _ = self.transcribe_block(
            audio_16k,
            allowed=allowed_languages(language, allowed),
            script=script,
            model_name=model_name,
            device_pref=device_pref,
        )
        return text

    @staticmethod
    def _decode_audio_file_16k(file_path: str) -> tuple[np.ndarray, float]:
        """Decode any audio/video file to 16kHz mono float32 using PyAV (compatible with PyAV 19+)."""
        import av

        resampler = av.audio.resampler.AudioResampler(
            format="fltp",
            layout="mono",
            rate=16000,
        )
        chunks: list[np.ndarray] = []
        with av.open(file_path, mode="r") as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise ValueError("No audio stream found in file.")
            stream = audio_streams[0]
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray()
                    chunks.append(arr.reshape(-1).astype(np.float32))
            for resampled in resampler.resample(None):
                arr = resampled.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.float32))

        if not chunks:
            return np.zeros(0, dtype=np.float32), 0.0
        audio = np.concatenate(chunks)
        return audio, round(float(audio.size) / 16000.0, 2)

    @staticmethod
    def _speech_blocks(audio_16k: np.ndarray) -> list[tuple[int, int]]:
        """Split audio at pauses into (start, end) sample ranges, so language can change between them."""
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        speech = get_speech_timestamps(
            audio_16k,
            VadOptions(
                min_silence_duration_ms=500,
                max_speech_duration_s=_MAX_BLOCK_SECONDS,
                speech_pad_ms=200,
            ),
        )
        blocks: list[tuple[int, int]] = []
        for region in speech:
            start, end = int(region["start"]), int(region["end"])
            # Join close regions: very short blocks give poor language detection
            if (
                blocks
                and start - blocks[-1][1] <= 16000
                and end - blocks[-1][0] <= _MAX_BLOCK_SECONDS * 16000
            ):
                blocks[-1] = (blocks[-1][0], end)
            else:
                blocks.append((start, end))
        return blocks

    def transcribe_audio_file(
        self,
        file_path: str,
        model_name: str = "large-v3-turbo",
        device_pref: str = "auto",
        language: str = "auto",
        *,
        allowed: Optional[list[str]] = None,
        script: str = "traditional",
    ) -> tuple[list[dict], float]:
        """Transcribe an audio/video file and return (segments, duration_seconds)."""
        audio_16k, duration = self._decode_audio_file_16k(file_path)
        if audio_16k.size == 0:
            return [], 0.0

        langs = allowed_languages(language, allowed)
        results: list[dict] = []
        for start, end in self._speech_blocks(audio_16k):
            text, lang = self.transcribe_block(
                audio_16k[start:end],
                allowed=langs,
                script=script,
                model_name=model_name,
                device_pref=device_pref,
                accurate=True,
            )
            if not text:
                continue
            results.append(
                {
                    "timestamp": round(start / 16000.0, 2),
                    "source": "file",
                    "speaker": "Audio",
                    "text": text,
                    "lang": lang,
                }
            )
        return results, duration
