"""The evaluation must drive the app's own passes. Whisper and the speaker models are faked."""
from __future__ import annotations

import time

import numpy as np
import pytest

from backend import audio_capture
from backend.speakers import Turn, VoiceStore
from backend.transcriber import WhisperTranscriber
from evals import datasets, pipeline

SR = 16000
ANA = [1.0, 0.0]
BEN = [0.0, 1.0]


class FakeTranscriber:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    _decode_audio_file_16k = staticmethod(WhisperTranscriber._decode_audio_file_16k)

    def _speech_blocks(self, audio):
        return [(0, len(audio))]

    def transcribe_block(self, audio, **kwargs):
        self.calls.append({"samples": len(audio), **kwargs})
        return f"text {len(self.calls)}", "en"


class FakeSpeakers:
    def __init__(self, turns=()) -> None:
        self.turns = list(turns)

    def available(self):
        return True

    def diarize(self, audio, on_progress=None):
        for percent in range(0, 101, 5):
            if on_progress:
                on_progress(percent / 100)
        return list(self.turns)

    def embed(self, audio):
        return ANA if np.abs(audio).max() < 0.3 else BEN


def _tone(seconds, level=0.1):
    t = np.arange(int(SR * seconds)) / SR
    return (level * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _silence(seconds):
    return np.zeros(int(SR * seconds), dtype=np.float32)


def test_the_live_pass_cuts_at_pauses_like_a_recording():
    transcriber = FakeTranscriber()
    audio = np.concatenate([_tone(2), _silence(2), _tone(2)])

    text = pipeline.live_pass(audio, transcriber, pipeline.settings("cpu"))

    assert text == "text 1 text 2"
    assert len(transcriber.calls) == 2
    for call in transcriber.calls:
        assert not call.get("accurate")
        assert "prompt" not in call
        assert call["allowed"] == ["en", "tl", "zh"]
        assert call["device_pref"] == "cpu"


def test_long_speech_is_cut_at_the_apps_limit():
    transcriber = FakeTranscriber()

    pipeline.live_pass(_tone(30), transcriber, pipeline.settings("cpu"))

    lengths = [call["samples"] / SR for call in transcriber.calls]
    assert len(lengths) > 1
    assert max(lengths) <= 14


@pytest.mark.parametrize("fails", [False, True])
def test_the_real_clock_comes_back(fails):
    transcriber = FakeTranscriber()
    if fails:
        def _boom(audio, **kwargs):
            raise RuntimeError("made-up failure")

        transcriber.transcribe_block = _boom
        with pytest.raises(RuntimeError):
            pipeline.live_pass(_tone(2), transcriber, pipeline.settings("cpu"))
    else:
        pipeline.live_pass(_tone(2), transcriber, pipeline.settings("cpu"))

    assert audio_capture.time is time


def test_the_careful_pass_is_the_redo(tmp_path):
    wav = tmp_path / "a.wav"
    datasets.write_wav(wav, _tone(6))
    transcriber = FakeTranscriber()
    speakers = FakeSpeakers([Turn(0.0, 2.0, 0), Turn(3.0, 5.0, 1)])

    text = pipeline.careful_pass(
        wav, transcriber, speakers, pipeline.settings("cpu"), tmp_path / "work"
    )

    assert text == "text 1 text 2"
    assert [call["accurate"] for call in transcriber.calls] == [True, True]
    assert transcriber.calls[1]["prompt"] == "text 1"


def test_diarizing_shows_progress(capsys):
    turns = [Turn(0.0, 1.0, 0)]

    assert pipeline.diarize(_tone(1), FakeSpeakers(turns)) == turns

    lines = capsys.readouterr().out.split("\n")
    assert [line.strip() for line in lines if line] == [f"speakers {p}%" for p in range(10, 101, 10)]


def test_a_remembered_voice_is_named(tmp_path):
    store = VoiceStore(tmp_path / "speakers.json")
    store.remember("MEE014", BEN)
    audio = np.concatenate([_tone(4), _tone(4, level=0.5)])
    turns = [Turn(0.0, 4.0, 0), Turn(4.0, 8.0, 1)]

    pieces, voices, suggestions = pipeline.label_meeting(
        audio, turns, FakeTranscriber(), FakeSpeakers(), store
    )

    assert pieces == [(0.0, 4.0, "Speaker 1"), (4.0, 8.0, "MEE014")]
    assert voices["MEE014"] == pytest.approx(BEN)
    assert suggestions == {}


@pytest.mark.parametrize("used", ["cpu", "cuda"])
def test_cuda_must_really_be_cuda(monkeypatch, used):
    class Loaded:
        def ensure_loaded(self, model, device):
            self.asked = (model, device)

        @property
        def status(self):
            return {"device": used}

    monkeypatch.setattr(pipeline, "WhisperTranscriber", Loaded)

    if used == "cpu":
        with pytest.raises(RuntimeError, match="CPU"):
            pipeline.load_transcriber("cuda", "large-v3-turbo")
    else:
        assert pipeline.load_transcriber("cuda", "large-v3-turbo").asked == ("large-v3-turbo", "cuda")
    assert pipeline.load_transcriber("auto", "tiny").asked == ("tiny", "auto")
