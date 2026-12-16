from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path
from typing import Optional

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np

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
    {"id": "small.en", "name": "Small (English) — Recommended", "size": "~485 MB", "speed": "Fast & accurate"},
    {"id": "medium.en", "name": "Medium (English)", "size": "~1.5 GB", "speed": "High accuracy"},
    {"id": "small", "name": "Small (Multilingual)", "size": "~485 MB", "speed": "Fast, 99 languages"},
    {"id": "medium", "name": "Medium (Multilingual)", "size": "~1.5 GB", "speed": "High accuracy, multilingual"},
    {"id": "large-v3-turbo", "name": "Large v3 Turbo (Multilingual)", "size": "~1.6 GB", "speed": "Best accuracy (GPU)"},
]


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
        self._lock = threading.Lock()
        self._model = None
        self._model_name: Optional[str] = None
        self._device_used: str = "unloaded"
        self._compute_type_used: str = ""
        self._loading: bool = False
        self._last_error: Optional[str] = None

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
        }

    @staticmethod
    def is_cuda_available() -> bool:
        try:
            import ctranslate2

            return ctranslate2.get_cuda_device_count() > 0
        except Exception:
            return False

    def ensure_loaded(self, model_name: str = "small.en", device_pref: str = "auto") -> None:
        with self._lock:
            if (
                self._model is not None
                and self._model_name == model_name
                and (device_pref == "auto" or self._device_used == device_pref)
            ):
                return

            self._loading = True
            self._last_error = None
            try:
                from faster_whisper import WhisperModel

                use_cuda = False
                if device_pref == "cuda":
                    use_cuda = self.is_cuda_available()
                elif device_pref == "auto":
                    use_cuda = self.is_cuda_available()

                if use_cuda:
                    try:
                        logger.info("Loading Whisper '%s' on CUDA (int8_float16)...", model_name)
                        model = WhisperModel(
                            model_name,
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
                    model_name,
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
        """Release Whisper model from GPU/CPU memory (frees VRAM for local Ollama)."""
        with self._lock:
            if self._model is not None:
                import gc

                self._model = None
                self._device_used = "unloaded"
                self._compute_type_used = ""
                gc.collect()
                logger.info("Unloaded Whisper model to free GPU/CPU memory.")

    def transcribe_chunk(
        self,
        audio_16k: np.ndarray,
        model_name: str = "small.en",
        device_pref: str = "auto",
        language: str = "auto",
    ) -> str:
        """Transcribe a 16kHz mono float32 numpy array into clean text."""
        if audio_16k.size < 3200:  # < 0.2s
            return ""

        self.ensure_loaded(model_name, device_pref)
        lang_arg = None if (not language or language == "auto" or model_name.endswith(".en")) else language

        with self._lock:
            assert self._model is not None
            segments, _ = self._model.transcribe(
                audio_16k,
                language=lang_arg,
                beam_size=2,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                vad_filter=True,
                vad_parameters={
                    "min_silence_duration_ms": 450,
                    "speech_pad_ms": 200,
                    "threshold": 0.45,
                },
            )
            pieces: list[str] = []
            for seg in segments:
                text = seg.text.strip()
                if not text:
                    continue
                if seg.no_speech_prob > 0.72:
                    continue
                if text.lower() in _HALLUCINATION_PHRASES and seg.no_speech_prob > 0.35:
                    continue
                pieces.append(text)

        result = " ".join(pieces).strip()
        if result.lower() in _HALLUCINATION_PHRASES and len(audio_16k) < 16000 * 2:
            return ""
        return result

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

    def transcribe_audio_file(
        self,
        file_path: str,
        model_name: str = "small.en",
        device_pref: str = "auto",
        language: str = "auto",
    ) -> tuple[list[dict], float]:
        """Transcribe an audio/video file and return (segments, duration_seconds)."""
        audio_16k, duration = self._decode_audio_file_16k(file_path)
        if audio_16k.size == 0:
            return [], 0.0

        self.ensure_loaded(model_name, device_pref)
        lang_arg = None if (not language or language == "auto" or model_name.endswith(".en")) else language

        with self._lock:
            assert self._model is not None
            segments, _ = self._model.transcribe(
                audio_16k,
                language=lang_arg,
                beam_size=3,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
            )
            results: list[dict] = []
            for seg in segments:
                text = seg.text.strip()
                if not text or seg.no_speech_prob > 0.8:
                    continue
                results.append(
                    {
                        "timestamp": round(float(seg.start), 2),
                        "source": "file",
                        "speaker": "Audio",
                        "text": text,
                    }
                )
            return results, duration
