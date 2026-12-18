from __future__ import annotations

import threading

import faster_whisper
import faster_whisper.utils
import huggingface_hub
import pytest

from backend import model_download
from backend.model_download import DownloadState
from backend.transcriber import WhisperTranscriber


def _model_folder(tmp_path):
    folder = tmp_path / "snapshot"
    folder.mkdir()
    (folder / "model.bin").write_bytes(b"x")
    (folder / "config.json").write_text("{}")
    (folder / "tokenizer.json").write_text("{}")
    return str(folder)


def test_model_table_assumption_still_holds():
    # download() resolves short names with faster_whisper's own table; fail loudly if that changes
    assert "large-v3-turbo" in faster_whisper.utils._MODELS


def test_is_cached_false_when_missing(monkeypatch):
    def missing(name, local_files_only=False, **kwargs):
        raise OSError("not in cache")

    monkeypatch.setattr(faster_whisper.utils, "download_model", missing)
    assert model_download.is_cached("large-v3-turbo") is False


def test_is_cached_true_when_present(monkeypatch, tmp_path):
    folder = _model_folder(tmp_path)
    calls = []

    def present(name, local_files_only=False, **kwargs):
        calls.append(local_files_only)
        return folder

    monkeypatch.setattr(faster_whisper.utils, "download_model", present)
    assert model_download.is_cached("large-v3-turbo") is True
    assert calls == [True]


def test_is_cached_false_for_half_downloaded_folder(monkeypatch, tmp_path):
    folder = tmp_path / "snapshot"
    folder.mkdir()
    (folder / "config.json").write_text("{}")  # model.bin never finished
    monkeypatch.setattr(
        faster_whisper.utils, "download_model", lambda *a, **k: str(folder)
    )
    assert model_download.is_cached("large-v3-turbo") is False


def test_is_cached_false_without_tokenizer(monkeypatch, tmp_path):
    # files download in parallel, so an interrupted run can leave these two without the tokenizer
    folder = tmp_path / "snapshot"
    folder.mkdir()
    (folder / "model.bin").write_bytes(b"x")
    (folder / "config.json").write_text("{}")
    monkeypatch.setattr(
        faster_whisper.utils, "download_model", lambda *a, **k: str(folder)
    )
    assert model_download.is_cached("large-v3-turbo") is False


def test_is_cached_true_for_a_model_folder(tmp_path):
    assert model_download.is_cached(str(tmp_path)) is True


def _fake_snapshot(monkeypatch, body):
    seen = {}

    def snapshot_download(repo_id, **kwargs):
        seen["repo_id"] = repo_id
        seen["kwargs"] = kwargs
        return body(kwargs["tqdm_class"])

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    return seen


def test_download_reports_progress(monkeypatch):
    state = DownloadState()
    mid_run = {}

    def body(tqdm_class):
        # the bars huggingface_hub makes: files, then bytes transferred, then bytes reconstructed
        files = tqdm_class(desc="Fetching 3 files", total=3, unit="it")
        transfer = tqdm_class(
            name="t", desc="Downloading bytes", total=0, initial=0, unit="B", disable=None
        )
        rebuilt = tqdm_class(
            name="r", desc="Reconstructing (incomplete total...)", total=0, initial=0, unit="B"
        )
        rebuilt.total = 100  # hf sets the total as an attribute, not in the constructor
        transfer.total = 500  # must not leak into the totals
        transfer.update(300)
        rebuilt.update(40)
        files.update(1)
        mid_run.update(state.snapshot())
        rebuilt.update(60)
        return "/models/large"

    seen = _fake_snapshot(monkeypatch, body)
    assert model_download.download("large-v3-turbo", state) == "/models/large"
    assert mid_run == {"active": True, "done_bytes": 40, "total_bytes": 100, "error": None}
    assert seen["repo_id"] == faster_whisper.utils._MODELS["large-v3-turbo"]
    assert "model.bin" in seen["kwargs"]["allow_patterns"]
    assert state.total_bytes == 100
    assert state.done_bytes == 100
    assert state.active is False
    assert state.error is None


def test_download_progress_survives_parallel_updates(monkeypatch):
    state = DownloadState()

    def body(tqdm_class):
        bar = tqdm_class(desc="Reconstructing", total=0, unit="B")
        bar.total = 8000

        def work():
            for _ in range(1000):
                bar.update(1)

        threads = [threading.Thread(target=work) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return "/models/large"

    _fake_snapshot(monkeypatch, body)
    model_download.download("large-v3-turbo", state)
    assert state.done_bytes == 8000


def test_download_treats_an_unknown_name_as_a_repo_id(monkeypatch):
    seen = _fake_snapshot(monkeypatch, lambda cls: "/models/custom")
    model_download.download("someone/faster-whisper-custom", DownloadState())
    assert seen["repo_id"] == "someone/faster-whisper-custom"


def test_download_failure_sets_error(monkeypatch):
    state = DownloadState()

    def body(tqdm_class):
        raise OSError("offline")

    _fake_snapshot(monkeypatch, body)
    with pytest.raises(OSError):
        model_download.download("large-v3-turbo", state)
    assert state.error == "offline"
    assert state.active is False


def test_retry_clears_the_old_error(monkeypatch):
    state = DownloadState(error="offline")
    _fake_snapshot(monkeypatch, lambda cls: "/models/large")
    model_download.download("large-v3-turbo", state)
    assert state.error is None


class _FakeWhisperModel:
    created: list = []

    def __init__(self, name, **kwargs):
        self.name = name
        self.kwargs = kwargs
        _FakeWhisperModel.created.append(self)

    def transcribe(self, *args, **kwargs):
        return iter([]), None


@pytest.fixture
def transcriber(monkeypatch):
    _FakeWhisperModel.created = []
    monkeypatch.setattr(faster_whisper, "WhisperModel", _FakeWhisperModel)
    monkeypatch.setattr(WhisperTranscriber, "is_cuda_available", staticmethod(lambda: False))
    return WhisperTranscriber()


def test_status_includes_download_state(transcriber):
    assert transcriber.status["download"] == {
        "active": False,
        "done_bytes": 0,
        "total_bytes": 0,
        "error": None,
    }


def test_ensure_loaded_skips_download_when_cached(monkeypatch, transcriber):
    monkeypatch.setattr(model_download, "is_cached", lambda name: True)
    monkeypatch.setattr(
        model_download, "download", lambda *a: pytest.fail("must not download a cached model")
    )
    transcriber.ensure_loaded("large-v3-turbo", "cpu")
    assert [m.name for m in _FakeWhisperModel.created] == ["large-v3-turbo"]


def test_ensure_loaded_downloads_when_uncached(monkeypatch, transcriber):
    calls = []

    def fake_download(name, state):
        calls.append((name, state))
        return "/cache/large-v3-turbo-folder"

    monkeypatch.setattr(model_download, "is_cached", lambda name: False)
    monkeypatch.setattr(model_download, "download", fake_download)
    transcriber.ensure_loaded("large-v3-turbo", "cpu")
    assert len(calls) == 1
    assert calls[0][0] == "large-v3-turbo"
    assert _FakeWhisperModel.created[0].name == "/cache/large-v3-turbo-folder"
    assert transcriber.status["loaded"] is True
    assert transcriber.status["model"] == "large-v3-turbo"


def test_ensure_loaded_offline_raises_and_sets_last_error(monkeypatch, transcriber):
    def offline(name, state):
        state.error = "offline"
        raise OSError("offline")

    monkeypatch.setattr(model_download, "is_cached", lambda name: False)
    monkeypatch.setattr(model_download, "download", offline)
    with pytest.raises(OSError):
        transcriber.ensure_loaded("large-v3-turbo", "cpu")
    status = transcriber.status
    assert status["error"] == "offline"
    assert status["loading"] is False
    assert status["loaded"] is False
    assert status["download"]["error"] == "offline"


def test_ensure_downloaded_only_downloads_never_loads(monkeypatch, transcriber):
    monkeypatch.setattr(model_download, "is_cached", lambda name: False)
    monkeypatch.setattr(model_download, "download", lambda name, state: "/cache/folder")
    assert transcriber.ensure_downloaded("large-v3-turbo") == "/cache/folder"
    assert _FakeWhisperModel.created == []


def test_startup_download_swallows_failures(monkeypatch):
    from backend import main

    def offline(name):
        raise OSError("offline")

    monkeypatch.setattr(main.state.transcriber, "ensure_downloaded", offline)
    main._download_speech_model()  # must not raise


def test_ensure_downloaded_clears_a_stale_error_when_cached(monkeypatch, transcriber):
    transcriber._download.error = "offline"
    monkeypatch.setattr(model_download, "is_cached", lambda name: True)
    assert transcriber.ensure_downloaded("large-v3-turbo") == "large-v3-turbo"
    assert transcriber.status["download"]["error"] is None
