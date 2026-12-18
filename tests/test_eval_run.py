"""The runner from end to end, with made-up recordings, Whisper and speaker models."""
from __future__ import annotations

import json
import runpy
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from backend.speakers import Turn
from backend.transcriber import WhisperTranscriber
from evals import datasets, run

SR = 16000
SECTIONS = ["transcription", "codeswitch", "diarization", "memory", "speed"]


class FakeTranscriber:
    def __init__(self, device: str) -> None:
        self.status = {"device": "cpu" if device == "auto" else device}
        self.asked: list[str] = []

    _decode_audio_file_16k = staticmethod(WhisperTranscriber._decode_audio_file_16k)

    def _speech_blocks(self, audio):
        return [(0, len(audio))]

    def transcribe_block(self, audio, **kwargs):
        self.asked.append(kwargs["device_pref"])
        return "made up words", "en"


class FakeSpeakers:
    """Two turns, half each; how loud a voice is says whose it is."""

    def __init__(self, models_dir) -> None:
        self._seg_path = models_dir / "segmentation.onnx"
        self._emb_path = models_dir / "embedding.onnx"

    def available(self):
        return self._seg_path.exists() and self._emb_path.exists()

    def diarize(self, audio, on_progress=None):
        half = len(audio) / SR / 2
        return [Turn(0.0, half, 0), Turn(half, half * 2, 1)]

    def embed(self, audio):
        vector = [0.0] * 16
        vector[round(float(np.abs(audio).max()) / 0.05)] = 1.0
        return vector


def _tone(seconds, level):
    t = np.arange(int(SR * seconds)) / SR
    return (level * np.sin(2 * np.pi * 250 * t)).astype(np.float32)


@pytest.fixture
def fakes(tmp_path, monkeypatch):
    models = tmp_path / "private-models"
    models.mkdir()
    (models / "segmentation.onnx").write_bytes(b"segmentation")
    (models / "embedding.onnx").write_bytes(b"embedding")
    loaded: list[FakeTranscriber] = []

    def _load(device, model):
        loaded.append(FakeTranscriber(device))
        return loaded[-1]

    def _fleurs(lang, count):
        clips = []
        for n in range(count):
            path = tmp_path / "clips" / f"{lang}-{n}.wav"
            if not path.exists():
                datasets.write_wav(path, _tone(0.5, 0.1))
            clips.append(datasets.Clip(str(n), path, "made up words"))
        return clips

    def _ami(meeting):
        series = datasets.AMI_SERIES.index(meeting[:-1])
        people = [f"{meeting[:-1]}-{n}" for n in (1, 2)]
        levels = [0.05 * (2 * series + n) for n in (1, 2)]
        path = tmp_path / "meetings" / f"{meeting}.wav"
        datasets.write_wav(path, np.concatenate([_tone(4, level) for level in levels]))
        return path, [(0.0, 4.0, people[0]), (4.0, 8.0, people[1])]

    monkeypatch.setattr(run.pipeline, "load_transcriber", _load)
    monkeypatch.setattr(run, "IsolatedSpeakers", FakeSpeakers)
    monkeypatch.setattr(run.datasets, "fleurs", _fleurs)
    monkeypatch.setattr(run.datasets, "ami", _ami)
    monkeypatch.setattr(run, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(run, "WORK_DIR", tmp_path / "work")
    monkeypatch.setattr(run, "README", tmp_path / "README.md")
    monkeypatch.setattr(run, "_hardware", lambda: {"os": "o", "cpu": "c", "ram_gb": 1, "gpu": None})
    monkeypatch.setattr(run, "_revision", lambda model: "made-up")
    return tmp_path, models, loaded


def _run(fakes, *options):
    tmp_path, models, _ = fakes
    run.main([*options, "--models-dir", str(models)])
    [path] = (tmp_path / "results").glob("*.json")
    return path, json.loads(path.read_text(encoding="utf-8"))


def test_a_quick_run_fills_every_section(fakes):
    path, results = _run(fakes, "--quick", "--device", "cpu")

    assert path.name == f"{results['date']}-quick.json"
    assert results["complete"] is True
    assert list(results["sections"]) == SECTIONS
    assert results["device"] == "cpu"
    assert set(results["versions"]["speaker_models"]) == {"segmentation.onnx", "embedding.onnx"}
    sections = results["sections"]
    assert set(sections["transcription"]) == {"en", "zh", "tl"}
    assert sections["transcription"]["zh"]["unit"] == "char"
    assert [(r["pair"], r["pause_seconds"]) for r in sections["codeswitch"]] == [
        ("en+zh", 0.3), ("en+zh", 1.5), ("en+tl", 0.3), ("en+tl", 1.5)
    ]
    assert [m["meeting"] for m in sections["diarization"]["meetings"]] == ["ES2004a", "ES2004b"]
    assert sections["diarization"]["overall"]["app"]["strict"]["der"] == pytest.approx(0.0, abs=1e-3)
    assert sections["memory"]["known"]["named_right"] == 2
    assert sections["memory"]["unknown"]["unnamed"] == 2
    assert sections["memory"]["unknown_store_sizes"] == [0]
    [speed] = sections["speed"]["runs"]
    assert speed["device"] == "cpu" and speed["careful"]["rtf"] > 0
    markdown = path.with_suffix(".md").read_text(encoding="utf-8")
    assert "QUICK RUN" in markdown and "Speaker memory" in markdown


def test_no_private_folder_reaches_the_results(fakes):
    path, results = _run(fakes, "--quick", "--device", "cpu")

    for text in (path.read_text(encoding="utf-8"), path.with_suffix(".md").read_text(encoding="utf-8")):
        assert "private-models" not in text
        assert fakes[0].name not in text
    assert results["command"] == (
        "python evals/run.py --quick --device cpu --model large-v3-turbo --models-dir <dir>"
    )


def test_a_full_run_on_cuda_also_times_the_cpu(fakes):
    _, results = _run(fakes, "--full")

    assert results["device"] == "cuda"
    memory = results["sections"]["memory"]
    assert (memory["enrolled"], memory["not_enrolled"]) == (8, 0)
    assert memory["unknown_store_sizes"] == [6, 6, 6, 6]
    assert memory["known"]["named_right"] == 8
    assert memory["unknown"]["unnamed"] == 8
    assert [r["device"] for r in results["sections"]["speed"]["runs"]] == ["cuda", "cpu"]
    assert results["sections"]["transcription"]["en"]["clips"] == 100
    assert results["sections"]["codeswitch"][0]["items"] == 20
    assert set(fakes[2][1].asked) == {"cpu"}  # asking for cuda would reload the model on the GPU


def test_every_meeting_is_tested_when_asked(fakes):
    _, results = _run(fakes, "--quick", "--device", "cpu", "--meetings", "all")

    assert len(results["sections"]["diarization"]["meetings"]) == 4
    assert results["sections"]["memory"]["known"]["trials"] == 6


def test_a_quick_meeting_is_cut_short(fakes, monkeypatch):
    monkeypatch.setitem(run.SIZES, "quick", replace(run.SIZES["quick"], minutes=0.1))

    _, results = _run(fakes, "--quick", "--device", "cpu", "--only", "diarization")

    meeting = results["sections"]["diarization"]["meetings"][0]
    assert meeting["audio_seconds"] == 6.0
    assert meeting["app"]["strict"]["total"] == pytest.approx(6.0)


def test_part_of_a_run_is_kept_apart_and_marked(fakes):
    path, results = _run(fakes, "--quick", "--device", "cpu", "--only", "memory")

    assert path.name == f"{results['date']}-partial-quick.json"
    assert results["complete"] is False
    assert list(results["sections"]) == ["memory"]


def test_speed_brings_what_it_is_measured_on(fakes):
    _, results = _run(fakes, "--quick", "--device", "cpu", "--only", "speed")

    assert list(results["sections"]) == ["transcription", "diarization", "speed"]


def test_finished_sections_are_on_disk_when_a_later_one_fails(fakes, monkeypatch):
    def _boom(meeting):
        raise OSError("made-up failure")

    monkeypatch.setattr(run.datasets, "ami", _boom)

    with pytest.raises(OSError):
        _run(fakes, "--quick", "--device", "cpu")

    [path] = (fakes[0] / "results").glob("*.json")
    results = json.loads(path.read_text(encoding="utf-8"))
    assert list(results["sections"]) == ["transcription", "codeswitch"]
    assert results["complete"] is False


def test_a_full_run_can_fill_in_the_readme(fakes):
    readme = fakes[0] / "README.md"
    readme.write_text("<!-- evals:start -->\nPENDING\n<!-- evals:end -->\n", encoding="utf-8")

    _run(fakes, "--full", "--update-readme")

    text = readme.read_text(encoding="utf-8")
    assert "PENDING" not in text and "Speaker memory" in text


@pytest.mark.parametrize(
    "options",
    [["--quick", "--update-readme"], ["--full", "--only", "speed", "--update-readme"]],
    ids=["quick", "part"],
)
def test_the_readme_only_takes_a_complete_full_run(fakes, options):
    with pytest.raises(SystemExit):
        run.main([*options, "--models-dir", str(fakes[1])])


def test_a_readme_without_markers_stops_the_run_before_it_starts(fakes):
    (fakes[0] / "README.md").write_text("# App\n", encoding="utf-8")

    with pytest.raises(SystemExit, match="evals:start"):
        run.main(["--full", "--update-readme", "--models-dir", str(fakes[1])])

    assert fakes[2] == []  # no model was loaded


def test_missing_speaker_models_stop_the_run(fakes):
    with pytest.raises(SystemExit, match="--models-dir"):
        run.main(["--quick", "--models-dir", str(fakes[0] / "nowhere")])


def test_started_as_a_script_it_imports_the_repo(monkeypatch):
    """`python evals/run.py`, and its spawned diarization child, put evals/ first on the path."""
    root = Path(run.__file__).resolve().parent.parent
    monkeypatch.setattr(sys, "path", [str(root / "evals"), *sys.path])

    runpy.run_path(run.__file__, run_name="__mp_main__")

    assert sys.path[0] == str(root)
    assert str(root / "evals") not in sys.path
