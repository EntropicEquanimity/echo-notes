from __future__ import annotations

import json
import threading
from types import SimpleNamespace

import numpy as np

from backend import config
from backend.transcriber import WhisperTranscriber, pick_language, to_script


class FakeModel:
    def __init__(self, probs, text="hello there"):
        self.probs = probs
        self.text = text
        self.calls: list[dict] = []

    def detect_language(self, audio):
        return self.probs[0][0], self.probs[0][1], self.probs

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        return iter([SimpleNamespace(text=self.text, no_speech_prob=0.0)]), None


def _transcriber(monkeypatch, model):
    transcriber = WhisperTranscriber()
    monkeypatch.setattr(transcriber, "ensure_loaded", lambda *a, **k: None)
    transcriber._model = model
    return transcriber


def _block(transcriber, **kwargs):
    options = {
        "allowed": ["en", "tl", "zh"],
        "script": "traditional",
        "model_name": "large-v3-turbo",
        "device_pref": "auto",
    }
    options.update(kwargs)
    return transcriber.transcribe_block(np.zeros(16000, dtype=np.float32), **options)


def test_pick_language_ignores_disallowed():
    probs = [("ms", 0.6), ("tl", 0.3), ("en", 0.1)]
    assert pick_language(probs, ["en", "tl", "zh"]) == "tl"


def test_to_script():
    assert to_script("这个软件", "zh", "traditional") == "這個軟件"
    assert to_script("這個軟件", "zh", "simplified") == "这个软件"
    assert to_script("this software 这个", "en", "traditional") == "this software 这个"
    assert to_script("这个", "ja", "traditional") == "这个"


def test_transcribe_block_never_translates(monkeypatch):
    model = FakeModel([("zh", 0.9), ("en", 0.1)], text="这个软件")
    transcriber = _transcriber(monkeypatch, model)

    assert _block(transcriber) == ("這個軟件", "zh")
    assert _block(transcriber, accurate=True) == ("這個軟件", "zh")

    live, accurate = model.calls
    for call in model.calls:
        assert call["task"] == "transcribe"
        assert call["language"] == "zh"
        assert call["temperature"] == [0.0, 0.2, 0.4, 0.6]
        assert call["compression_ratio_threshold"] == 2.4
        assert call["condition_on_previous_text"] is False
    assert live["beam_size"] == 2
    assert accurate["beam_size"] == 5


def test_prompt_only_in_block_language(monkeypatch):
    model = FakeModel([("tl", 0.9), ("en", 0.1)], text="kumusta")
    transcriber = _transcriber(monkeypatch, model)

    _block(transcriber, prompt="We are going to review the plan for this week.")
    _block(transcriber, prompt="我們今天討論這個計畫。")
    _block(transcriber, prompt="Kumusta po kayo, ano ang balita sa mga bata?")

    assert [c["initial_prompt"] for c in model.calls] == [
        None,
        None,
        "Kumusta po kayo, ano ang balita sa mga bata?",
    ]


def test_file_segments_carry_lang(monkeypatch):
    transcriber = _transcriber(monkeypatch, FakeModel([("en", 0.9)]))
    audio = np.zeros(16000 * 4, dtype=np.float32)
    monkeypatch.setattr(transcriber, "_decode_audio_file_16k", lambda path: (audio, 4.0))
    monkeypatch.setattr(transcriber, "_speech_blocks", lambda a: [(8000, 24000)])

    segments, duration = transcriber.transcribe_audio_file("made-up.wav")

    assert duration == 4.0
    assert segments == [
        {
            "timestamp": 0.5,
            "source": "file",
            "speaker": "Audio",
            "text": "hello there",
            "lang": "en",
        }
    ]


def test_old_config_upgrades(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    monkeypatch.setattr(config, "CONFIG_PATH", path)
    old = {"notes_dir": str(tmp_path / "notes"), "whisper_model": "small.en"}
    path.write_text(json.dumps(old), encoding="utf-8")

    settings = config.load_settings()

    assert settings.whisper_model == "large-v3-turbo"
    assert settings.spoken_languages == ["en", "tl", "zh"]
    assert settings.chinese_script == "traditional"
    assert settings.config_version == 2
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["config_version"] == 2
    assert saved["whisper_model"] == "large-v3-turbo"

    # A choice made after the upgrade is kept
    saved["whisper_model"] = "medium"
    path.write_text(json.dumps(saved), encoding="utf-8")
    assert config.load_settings().whisper_model == "medium"


def test_unload_cannot_pull_the_model_from_a_running_block(monkeypatch):
    started, release = threading.Event(), threading.Event()

    class SlowModel(FakeModel):
        def detect_language(self, audio):
            started.set()
            release.wait(5)
            return super().detect_language(audio)

    transcriber = _transcriber(monkeypatch, SlowModel([("en", 0.9)]))
    results: list = []
    worker = threading.Thread(target=lambda: results.append(_block(transcriber)))
    worker.start()
    assert started.wait(5)
    unloader = threading.Thread(target=transcriber.unload)
    unloader.start()
    unloader.join(0.1)
    assert unloader.is_alive()

    release.set()
    worker.join(5)
    unloader.join(5)

    assert results == [("hello there", "en")]
    assert transcriber._model is None
