"""Diarization in a child process.

sherpa-onnx keeps Python's GIL for the whole of a diarization run, minutes for a long meeting. In
this process that would freeze the server and drop audio from a recording made meanwhile.
"""
from __future__ import annotations

import multiprocessing
from multiprocessing import shared_memory

import numpy as np

from .speakers import MIN_AUDIO_DURATION, SAMPLE_RATE, SherpaSpeakers, Turn


def _child(result, diarizer_class, models_dir, memory_name: str, samples: int) -> None:
    try:
        memory = shared_memory.SharedMemory(name=memory_name)
        try:
            audio = np.ndarray(samples, dtype=np.float32, buffer=memory.buf).copy()
        finally:
            memory.close()
        result.send((True, diarizer_class(models_dir).diarize(audio)))
    except Exception as exc:
        result.send((False, str(exc) or type(exc).__name__))


class IsolatedSpeakers(SherpaSpeakers):
    """SherpaSpeakers whose diarize() runs elsewhere. embed() releases the GIL and stays here."""

    diarizer_class = SherpaSpeakers

    def diarize(self, audio_16k: np.ndarray) -> list[Turn]:
        audio = np.asarray(audio_16k, dtype=np.float32)
        if len(audio) < MIN_AUDIO_DURATION * SAMPLE_RATE:
            return []
        context = multiprocessing.get_context("spawn")
        # Shared memory, so an hour of audio is not pickled (which would hold the GIL too)
        memory = shared_memory.SharedMemory(create=True, size=audio.nbytes)
        try:
            np.ndarray(audio.shape, dtype=np.float32, buffer=memory.buf)[:] = audio
            receive, send = context.Pipe(duplex=False)
            child = context.Process(
                target=_child,
                args=(send, self.diarizer_class, self._models_dir, memory.name, audio.size),
                daemon=True,
            )
            with receive:
                child.start()
                send.close()  # so a dead child ends recv() instead of leaving it waiting
                try:
                    ok, value = receive.recv()
                except EOFError:
                    raise RuntimeError("Speaker separation stopped unexpectedly.") from None
                finally:
                    child.join()
        finally:
            memory.close()
            memory.unlink()
        if not ok:
            raise RuntimeError(value)
        return value
