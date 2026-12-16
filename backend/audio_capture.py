from __future__ import annotations

import logging
import math
import queue
import threading
import time
import wave
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from scipy.signal import resample_poly

logger = logging.getLogger("echo_notes.audio")

TARGET_SAMPLE_RATE = 16000


@dataclass
class AudioChunk:
    source: str  # "system" | "mic"
    speaker: str  # "System Audio" | "You"
    timestamp: float  # seconds since meeting start
    audio: np.ndarray  # float32 16kHz mono


def list_audio_devices() -> dict:
    """List Windows WASAPI loopback (system audio) and microphone devices."""
    import pyaudiowpatch as pyaudio

    system_devices: list[dict] = []
    mic_devices: list[dict] = []
    default_loopback_index: Optional[int] = None
    default_mic_index: Optional[int] = None

    with pyaudio.PyAudio() as p:
        try:
            default_lb = p.get_default_wasapi_loopback()
            default_loopback_index = int(default_lb["index"])
        except Exception as exc:
            logger.warning("Could not query default WASAPI loopback: %s", exc)

        try:
            default_in = p.get_default_input_device_info()
            default_mic_index = int(default_in["index"])
        except Exception as exc:
            logger.warning("Could not query default microphone: %s", exc)

        wasapi_host_idx: Optional[int] = None
        try:
            wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
            wasapi_host_idx = int(wasapi_info["index"])
        except Exception:
            pass

        for dev in p.get_loopback_device_info_generator():
            idx = int(dev["index"])
            system_devices.append(
                {
                    "index": idx,
                    "name": str(dev["name"]),
                    "channels": int(dev["maxInputChannels"]),
                    "sample_rate": int(dev["defaultSampleRate"]),
                    "is_default": idx == default_loopback_index,
                }
            )

        device_count = p.get_device_count()
        seen_mic_names: set[str] = set()
        for i in range(device_count):
            try:
                dev = p.get_device_info_by_index(i)
            except Exception:
                continue
            if dev.get("isLoopbackDevice", False):
                continue
            if int(dev.get("maxInputChannels", 0)) <= 0:
                continue
            # Prefer WASAPI devices if available, plus always keep default mic
            if (
                wasapi_host_idx is not None
                and int(dev.get("hostApi", -1)) != wasapi_host_idx
                and i != default_mic_index
            ):
                continue
            name = str(dev["name"])
            if name in seen_mic_names and i != default_mic_index:
                continue
            seen_mic_names.add(name)
            mic_devices.append(
                {
                    "index": i,
                    "name": name,
                    "channels": int(dev["maxInputChannels"]),
                    "sample_rate": int(dev["defaultSampleRate"]),
                    "is_default": i == default_mic_index,
                }
            )

    return {
        "system_devices": system_devices,
        "mic_devices": mic_devices,
        "default_system_index": default_loopback_index,
        "default_mic_index": default_mic_index,
    }


def _to_mono_16k(pcm_bytes: bytes, channels: int, sample_rate: int) -> np.ndarray:
    """Convert raw int16 PCM bytes to float32 16kHz mono."""
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        # Truncate to exact multiple of channels
        usable = (samples.size // channels) * channels
        samples = samples[:usable].reshape(-1, channels).mean(axis=1)
    if sample_rate == TARGET_SAMPLE_RATE or samples.size == 0:
        return samples
    g = math.gcd(TARGET_SAMPLE_RATE, sample_rate)
    up = TARGET_SAMPLE_RATE // g
    down = sample_rate // g
    resampled = resample_poly(samples, up, down).astype(np.float32)
    return resampled


class _StreamChunker:
    """Pause-aware voice activity chunker for one audio stream."""

    def __init__(
        self,
        source: str,
        speaker: str,
        vad_threshold: float,
        silence_duration: float,
        max_chunk_duration: float,
    ) -> None:
        self.source = source
        self.speaker = speaker
        self.vad_threshold = vad_threshold
        self.silence_duration = silence_duration
        self.max_chunk_duration = max_chunk_duration

        self._pre_roll: deque[np.ndarray] = deque(maxlen=4)
        self._speech_frames: list[np.ndarray] = []
        self._speech_samples: int = 0
        self._speech_start_ts: float = 0.0
        self._in_speech: bool = False
        self._last_voice_wall: float = 0.0
        self.current_level: float = 0.0
        self._last_audio_wall: float = 0.0

    def push_audio(self, samples_16k: np.ndarray, meeting_elapsed: float) -> Optional[AudioChunk]:
        now = time.monotonic()
        self._last_audio_wall = now
        if samples_16k.size == 0:
            return None

        rms = float(np.sqrt(np.mean(samples_16k * samples_16k)))
        # Normalize meter smoothly for UI display (0.0 .. 1.0)
        meter = min(1.0, rms * 8.5)
        self.current_level = max(meter, self.current_level * 0.55)

        is_voice = rms >= self.vad_threshold

        if is_voice:
            self._last_voice_wall = now
            if not self._in_speech:
                self._in_speech = True
                self._speech_start_ts = max(0.0, meeting_elapsed - 0.35)
                self._speech_frames = list(self._pre_roll)
                self._speech_samples = sum(f.size for f in self._speech_frames)
            self._speech_frames.append(samples_16k)
            self._speech_samples += samples_16k.size
        else:
            self._pre_roll.append(samples_16k)
            if self._in_speech:
                self._speech_frames.append(samples_16k)
                self._speech_samples += samples_16k.size
                if (now - self._last_voice_wall) >= self.silence_duration:
                    return self._flush()

        # Max duration safeguard for continuous speech
        if self._in_speech and (self._speech_samples / TARGET_SAMPLE_RATE) >= self.max_chunk_duration:
            return self._flush()

        return None

    def tick(self) -> Optional[AudioChunk]:
        """Called periodically even when WASAPI loopback sends no packets (total silence)."""
        now = time.monotonic()
        if (now - self._last_audio_wall) > 0.15:
            self.current_level *= 0.6
            if self.current_level < 0.01:
                self.current_level = 0.0

        if self._in_speech and (now - self._last_voice_wall) >= self.silence_duration:
            return self._flush()
        return None

    def flush(self) -> Optional[AudioChunk]:
        if self._in_speech and self._speech_samples >= int(TARGET_SAMPLE_RATE * 0.35):
            return self._flush()
        self._reset()
        return None

    def _flush(self) -> Optional[AudioChunk]:
        if not self._speech_frames:
            self._reset()
            return None
        audio = np.concatenate(self._speech_frames)
        ts = self._speech_start_ts
        self._reset()
        if audio.size < int(TARGET_SAMPLE_RATE * 0.35):
            return None
        return AudioChunk(
            source=self.source,
            speaker=self.speaker,
            timestamp=round(ts, 2),
            audio=audio,
        )

    def _reset(self) -> None:
        self._speech_frames = []
        self._speech_samples = 0
        self._in_speech = False


class DualAudioCapture:
    """Captures Windows WASAPI system loopback + microphone concurrently via non-blocking callbacks."""

    def __init__(
        self,
        capture_system: bool,
        capture_mic: bool,
        system_device_index: Optional[int],
        mic_device_index: Optional[int],
        vad_threshold: float,
        silence_duration: float,
        max_chunk_duration: float,
        on_chunk: Callable[[AudioChunk], None],
        on_levels: Callable[[float, float, float], None],
        wav_output_path: Optional[Path] = None,
    ) -> None:
        self.capture_system = capture_system
        self.capture_mic = capture_mic
        self.system_device_index = system_device_index
        self.mic_device_index = mic_device_index
        self.on_chunk = on_chunk
        self.on_levels = on_levels
        self.wav_output_path = wav_output_path

        self._sys_chunker = _StreamChunker(
            "system", "System Audio", vad_threshold, silence_duration, max_chunk_duration
        )
        self._mic_chunker = _StreamChunker(
            "mic", "You", vad_threshold * 1.15, silence_duration, max_chunk_duration
        )

        self._raw_queue: queue.Queue[tuple[str, bytes, int, int, float]] = queue.Queue(maxsize=400)
        self._stop_event = threading.Event()
        self._paused = False
        self._started_wall: float = 0.0
        self._paused_total: float = 0.0
        self._pause_started_wall: Optional[float] = None

        self._pa = None
        self._streams: list = []
        self._worker_thread: Optional[threading.Thread] = None
        self._wav_file: Optional[wave.Wave_write] = None
        self.active_sources: list[str] = []
        self.warnings: list[str] = []

    @property
    def elapsed_seconds(self) -> float:
        if not self._started_wall:
            return 0.0
        now = time.monotonic()
        paused = self._paused_total
        if self._paused and self._pause_started_wall is not None:
            paused += now - self._pause_started_wall
        return max(0.0, now - self._started_wall - paused)

    @property
    def is_paused(self) -> bool:
        return self._paused

    def start(self) -> None:
        import pyaudiowpatch as pyaudio

        self._pa = pyaudio.PyAudio()
        self._started_wall = time.monotonic()
        self._stop_event.clear()

        if self.wav_output_path is not None:
            self.wav_output_path.parent.mkdir(parents=True, exist_ok=True)
            wf = wave.open(str(self.wav_output_path), "wb")
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(TARGET_SAMPLE_RATE)
            self._wav_file = wf

        if self.capture_system:
            try:
                dev = (
                    self._pa.get_device_info_by_index(self.system_device_index)
                    if self.system_device_index is not None
                    else self._pa.get_default_wasapi_loopback()
                )
                self._open_stream("system", dev)
                self.active_sources.append("system")
                logger.info("Opened WASAPI loopback: %s", dev["name"])
            except Exception as exc:
                msg = f"System audio loopback unavailable: {exc}"
                logger.warning(msg)
                self.warnings.append(msg)

        if self.capture_mic:
            try:
                dev = (
                    self._pa.get_device_info_by_index(self.mic_device_index)
                    if self.mic_device_index is not None
                    else self._pa.get_default_input_device_info()
                )
                self._open_stream("mic", dev)
                self.active_sources.append("mic")
                logger.info("Opened microphone: %s", dev["name"])
            except Exception as exc:
                msg = f"Microphone unavailable: {exc}"
                logger.warning(msg)
                self.warnings.append(msg)

        if not self._streams:
            self._cleanup_audio()
            raise RuntimeError(
                "Could not open any audio device. " + " | ".join(self.warnings)
            )

        self._worker_thread = threading.Thread(
            target=self._process_loop, name="audio-processor", daemon=True
        )
        self._worker_thread.start()

    def _open_stream(self, source: str, dev: dict) -> None:
        import pyaudiowpatch as pyaudio

        channels = max(1, min(int(dev["maxInputChannels"]), 2))
        sample_rate = int(dev["defaultSampleRate"])
        frames_per_buffer = max(512, int(sample_rate * 0.1))  # ~100ms callbacks

        def _cb(in_data, frame_count, time_info, status_flags):
            if not self._paused and not self._stop_event.is_set() and in_data:
                try:
                    self._raw_queue.put_nowait(
                        (source, in_data, channels, sample_rate, self.elapsed_seconds)
                    )
                except queue.Full:
                    pass
            return (None, pyaudio.paContinue)

        stream = self._pa.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=sample_rate,
            input=True,
            input_device_index=int(dev["index"]),
            frames_per_buffer=frames_per_buffer,
            stream_callback=_cb,
        )
        stream.start_stream()
        self._streams.append(stream)

    def pause(self) -> None:
        if not self._paused:
            self._paused = True
            self._pause_started_wall = time.monotonic()

    def resume(self) -> None:
        if self._paused:
            if self._pause_started_wall is not None:
                self._paused_total += time.monotonic() - self._pause_started_wall
            self._pause_started_wall = None
            self._paused = False

    def stop(self) -> float:
        final_duration = self.elapsed_seconds
        self._stop_event.set()
        self._cleanup_audio()
        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=3.0)

        # Flush any trailing speech chunks
        for chunker in (self._sys_chunker, self._mic_chunker):
            chunk = chunker.flush()
            if chunk is not None:
                try:
                    self.on_chunk(chunk)
                except Exception:
                    logger.exception("Error emitting final audio chunk")

        if self._wav_file is not None:
            try:
                self._wav_file.close()
            except Exception:
                pass
            self._wav_file = None

        return round(final_duration, 1)

    def _cleanup_audio(self) -> None:
        for stream in self._streams:
            try:
                if stream.is_active():
                    stream.stop_stream()
                stream.close()
            except Exception:
                pass
        self._streams.clear()

        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None

    def _process_loop(self) -> None:
        last_level_emit = 0.0
        while not self._stop_event.is_set():
            try:
                source, pcm_bytes, channels, sr, elapsed = self._raw_queue.get(timeout=0.08)
                samples_16k = _to_mono_16k(pcm_bytes, channels, sr)

                if self._wav_file is not None and samples_16k.size > 0:
                    try:
                        int16_data = np.clip(samples_16k * 32767.0, -32768, 32767).astype(np.int16)
                        self._wav_file.writeframes(int16_data.tobytes())
                    except Exception:
                        pass

                chunker = self._sys_chunker if source == "system" else self._mic_chunker
                chunk = chunker.push_audio(samples_16k, elapsed)
                if chunk is not None:
                    self.on_chunk(chunk)
            except queue.Empty:
                pass
            except Exception:
                logger.exception("Error processing audio packet")

            # Periodic silence watchdog + UI level broadcast (~12 Hz)
            now = time.monotonic()
            if (now - last_level_emit) >= 0.085:
                last_level_emit = now
                for chunker in (self._sys_chunker, self._mic_chunker):
                    flushed = chunker.tick()
                    if flushed is not None:
                        try:
                            self.on_chunk(flushed)
                        except Exception:
                            logger.exception("Error emitting watchdog chunk")
                try:
                    sys_lvl = 0.0 if self._paused else round(self._sys_chunker.current_level, 3)
                    mic_lvl = 0.0 if self._paused else round(self._mic_chunker.current_level, 3)
                    self.on_levels(sys_lvl, mic_lvl, round(self.elapsed_seconds, 1))
                except Exception:
                    pass
