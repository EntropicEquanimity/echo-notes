from __future__ import annotations

import os
import time

import numpy as np
import pytest

from backend.diarize_process import IsolatedSpeakers
from backend.speakers import Turn


class ReportingDiarizer:
    """Stands in for the real models in the child process."""

    def __init__(self, models_dir):
        pass

    def diarize(self, audio, on_progress=None):
        return [Turn(start=float(audio[0]), end=len(audio) / 16000, cluster=os.getpid())]


class BrokenDiarizer(ReportingDiarizer):
    def diarize(self, audio, on_progress=None):
        raise ValueError("made-up model failure")


class CrashingDiarizer(ReportingDiarizer):
    def diarize(self, audio, on_progress=None):
        os._exit(3)


def _speakers(tmp_path, diarizer):
    speakers = IsolatedSpeakers(tmp_path)
    speakers.diarizer_class = diarizer
    return speakers


def test_diarization_runs_in_another_process(tmp_path):
    audio = np.full(16000, 0.25, dtype=np.float32)

    [turn] = _speakers(tmp_path, ReportingDiarizer).diarize(audio)

    assert (turn.start, turn.end) == (0.25, 1.0)
    assert turn.cluster != os.getpid()


@pytest.mark.parametrize(
    "diarizer, message",
    [(BrokenDiarizer, "made-up model failure"), (CrashingDiarizer, "stopped unexpectedly")],
    ids=["error", "crash"],
)
def test_child_failures_reach_the_caller(tmp_path, diarizer, message):
    with pytest.raises(RuntimeError, match=message):
        _speakers(tmp_path, diarizer).diarize(np.zeros(16000, dtype=np.float32))


def test_too_short_audio_starts_no_process(tmp_path):
    assert _speakers(tmp_path, CrashingDiarizer).diarize(np.zeros(100, dtype=np.float32)) == []


class SteppingDiarizer(ReportingDiarizer):
    def diarize(self, audio, on_progress=None):
        for fraction in (0.25, 0.251, 0.5, 1.0):
            on_progress(fraction)
        return []


class StuckDiarizer(ReportingDiarizer):
    def diarize(self, audio, on_progress=None):
        on_progress(0.1)
        time.sleep(60)


def test_progress_comes_back_from_the_child_once_per_percent(tmp_path):
    seen: list[float] = []

    _speakers(tmp_path, SteppingDiarizer).diarize(np.zeros(16000, dtype=np.float32), seen.append)

    assert seen == [0.25, 0.5, 1.0]


def test_a_progress_callback_that_raises_stops_the_child(tmp_path):
    speakers = _speakers(tmp_path, StuckDiarizer)

    def _stop(fraction):
        raise KeyError("stop")

    started = time.monotonic()
    with pytest.raises(KeyError):
        speakers.diarize(np.zeros(16000, dtype=np.float32), _stop)

    assert time.monotonic() - started < 30
    assert not speakers.children()
