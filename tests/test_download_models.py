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
