"""Diarization in a child process.

sherpa-onnx keeps Python's GIL for the whole of a diarization run, minutes for a long meeting. In
this process that would freeze the server and drop audio from a recording made meanwhile.
"""
from __future__ import annotations

import multiprocessing
import threading
from multiprocessing import shared_memory
from typing import Callable, Optional

import numpy as np

from .speakers import MIN_AUDIO_DURATION, SAMPLE_RATE, Interrupted, SherpaSpeakers, Turn


def _child(result, diarizer_class, models_dir, memory_name: str, samples: int) -> None:
    try:
        memory = shared_memory.SharedMemory(name=memory_name)
        try:
            audio = np.ndarray(samples, dtype=np.float32, buffer=memory.buf).copy()
        finally:
            memory.close()
        sent = -1

        def _report(fraction: float) -> None:
            nonlocal sent
            percent = int(fraction * 100)
            if percent > sent:
                sent = percent
                result.send((None, fraction))  # None: not the answer yet

        result.send((True, diarizer_class(models_dir).diarize(audio, _report)))
    except Exception as exc:
        result.send((False, str(exc) or type(exc).__name__))


class IsolatedSpeakers(SherpaSpeakers):
    """SherpaSpeakers whose diarize() runs elsewhere. embed() releases the GIL and stays here."""

    diarizer_class = SherpaSpeakers

    def __init__(self, models_dir) -> None:
        super().__init__(models_dir)
        self._children: set = set()
        self._children_lock = threading.Lock()
        self._closed = False

    def children(self) -> list:
        with self._children_lock:
            return list(self._children)

    def close(self) -> None:
        """Terminate running diarizations: a daemon child outlives os._exit on Windows."""
        with self._children_lock:
            self._closed = True
            children = list(self._children)
        for child in children:
            child.terminate()
            child.join(5)

    def diarize(
        self, audio_16k: np.ndarray, on_progress: Optional[Callable[[float], None]] = None
    ) -> list[Turn]:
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
                with self._children_lock:
                    if self._closed:
                        raise Interrupted()
                    child.start()
                    self._children.add(child)
                send.close()  # so a dead child ends recv() instead of leaving it waiting
                try:
                    # A child killed while starting never closes its end, so watch it too
                    while True:
                        while not receive.poll(0.2):
                            if not child.is_alive() and not receive.poll(0):
                                raise EOFError
                        ok, value = receive.recv()
                        if ok is not None:
                            break
                        if on_progress:
                            on_progress(value)
                except EOFError:
                    if self._closed:
                        raise Interrupted() from None
                    raise RuntimeError("Speaker separation stopped unexpectedly.") from None
                except BaseException:
                    child.terminate()  # nothing will read the rest, so do not wait for it
                    raise
                finally:
                    child.join()
                    with self._children_lock:
                        self._children.discard(child)
        finally:
            memory.close()
            memory.unlink()
        if not ok:
            raise RuntimeError(value)
        return value
