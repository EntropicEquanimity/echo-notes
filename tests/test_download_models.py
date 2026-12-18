from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "download_models.py"


def load_script():
    spec = importlib.util.spec_from_file_location("download_models_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_no_whisper_skips_whisper_download(tmp_path, monkeypatch):
    dm = load_script()

    def fake_fetch(url, dest):
        Path(dest).write_bytes(b"")

    class FakeTar:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extractall(self, path, filter=None):
            target = Path(path) / dm.SEGMENTATION
            target.mkdir(parents=True, exist_ok=True)
            (target / "model.onnx").write_bytes(b"")

    def fail_download(*args, **kwargs):
        raise AssertionError("Whisper must not be downloaded")

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.download_model = fail_download
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    monkeypatch.setattr(dm, "fetch", fake_fetch)
    monkeypatch.setattr(dm.tarfile, "open", lambda *a, **k: FakeTar())

    dm.main(dest=tmp_path, whisper=False)

    assert (tmp_path / dm.EMBEDDING).exists()
    assert (tmp_path / dm.SEGMENTATION / "model.onnx").exists()
    assert not (tmp_path / f"{dm.SEGMENTATION}.tar.bz2").exists()


def test_cli_flags_parse():
    dm = load_script()

    args = dm.parse_args(["--dest", "x", "--no-whisper"])
    assert args.dest == Path("x")
    assert args.whisper is False

    args = dm.parse_args([])
    assert args.dest is None
    assert args.whisper is True


def _fake_download(content: bytes):
    def urlretrieve(url, filename):
        Path(filename).write_bytes(content)
        return filename, None
    return urlretrieve


def test_fetch_keeps_a_download_whose_hash_matches(tmp_path, monkeypatch):
    dm = load_script()
    import hashlib

    content = b"speaker model bytes"
    monkeypatch.setattr(dm, "SHA256", {"model.onnx": hashlib.sha256(content).hexdigest()})
    monkeypatch.setattr(dm.urllib.request, "urlretrieve", _fake_download(content))

    dm.fetch("https://example.invalid/model.onnx", tmp_path / "model.onnx")

    assert (tmp_path / "model.onnx").read_bytes() == content
    assert not (tmp_path / "model.onnx.part").exists()


def test_fetch_deletes_a_download_whose_hash_differs_and_fails_loudly(tmp_path, monkeypatch):
    dm = load_script()
    import pytest

    monkeypatch.setattr(dm, "SHA256", {"model.onnx": "0" * 64})
    monkeypatch.setattr(dm.urllib.request, "urlretrieve", _fake_download(b"tampered"))

    with pytest.raises(dm.ModelHashError) as err:
        dm.fetch("https://example.invalid/model.onnx", tmp_path / "model.onnx")

    message = str(err.value)
    assert "model.onnx" in message and "0" * 64 in message
    assert not (tmp_path / "model.onnx").exists()
    assert not (tmp_path / "model.onnx.part").exists()


def test_fetch_refuses_a_file_with_no_pinned_hash(tmp_path, monkeypatch):
    dm = load_script()
    import pytest

    monkeypatch.setattr(dm, "SHA256", {})
    monkeypatch.setattr(dm.urllib.request, "urlretrieve", _fake_download(b"x"))

    with pytest.raises(dm.ModelHashError):
        dm.fetch("https://example.invalid/other.onnx", tmp_path / "other.onnx")
    assert list(tmp_path.iterdir()) == []


def test_both_speaker_downloads_are_pinned():
    dm = load_script()

    assert set(dm.SHA256) == {dm.EMBEDDING, f"{dm.SEGMENTATION}.tar.bz2"}
    assert all(len(h) == 64 and int(h, 16) >= 0 for h in dm.SHA256.values())


def test_cli_reports_a_hash_mismatch_and_exits_nonzero(tmp_path, monkeypatch, capsys):
    dm = load_script()
    import pytest

    def bad(*a, **k):
        raise dm.ModelHashError("SHA-256 mismatch for x")

    monkeypatch.setattr(dm, "main", bad)
    with pytest.raises(SystemExit) as exit_info:
        dm.cli(["--dest", str(tmp_path), "--no-whisper"])
    assert exit_info.value.code != 0
    assert "SHA-256 mismatch for x" in capsys.readouterr().err
