"""Smoke-test a built runtime and staged app. Prints OK and exits 0 when they work.

Run it with the runtime's Python, from the staged app folder:
    cd <build>\\app
    <build>\\runtime\\python.exe <repo>\\installer\\smoke.py

It proves the embeddable Python's ._pth finds `backend` through ..\\app, that the packages import,
that the CUDA DLL folders are registered from sys.prefix, and that speaker separation works in its
spawned child process. It plays no sound and opens no audio device. Importing backend.main writes a
default config.json and creates a notes folder, so it runs with a throwaway home folder and removes
any config.json or speakers.json it created in the app folder.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

# Keep the staged app free of bytecode caches, in this process and in spawned children
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL: {message}")


def generated_audio(seconds: float = 10.0, rate: int = 16000):
    """Two alternating synthetic 'voices' (harmonic tones with noise): no file, never played."""
    import numpy as np

    rng = np.random.default_rng(0)
    t = np.arange(int(seconds * rate)) / rate
    audio = np.zeros_like(t, dtype=np.float32)
    for index, start in enumerate(np.arange(0.0, seconds, 2.5)):
        pitch = 140.0 if index % 2 == 0 else 230.0
        span = (t >= start) & (t < start + 2.2)
        tone = sum(np.sin(2 * np.pi * pitch * k * t) / k for k in range(1, 6))
        audio[span] = (0.3 * tone[span]).astype(np.float32)
    audio += (0.01 * rng.standard_normal(len(t))).astype(np.float32)
    return audio


def main() -> int:
    app_dir = Path.cwd().resolve()
    runtime = Path(sys.prefix).resolve()
    print(f"sys.prefix = {runtime}")
    print(f"app folder = {app_dir}")
    check((runtime / "python314._pth").exists(), "not running on the embeddable runtime")
    check((app_dir / "backend" / "__init__.py").exists(), "run this from the staged app folder")
    for entry in sys.path:
        p = Path(entry).resolve() if entry else app_dir
        check(p == runtime or runtime in p.parents or p == app_dir or app_dir in p.parents,
              f"sys.path leaks outside runtime/app: {entry}")

    created = [name for name in ("config.json", "speakers.json") if not (app_dir / name).exists()]
    home = Path(tempfile.mkdtemp(prefix="echo-smoke-"))
    os.environ["USERPROFILE"] = str(home)
    os.environ["HOME"] = str(home)
    try:
        import backend.main  # noqa: F401  (the whole app: FastAPI routes, transcriber, speakers)
        import backend.transcriber
        import ctranslate2
        import faster_whisper  # noqa: F401
        import pyaudiowpatch  # noqa: F401
        import sherpa_onnx  # noqa: F401

        check(Path(backend.__file__).resolve().parent == app_dir / "backend",
              f"backend imported from {backend.__file__}")

        nvidia = runtime / "Lib" / "site-packages" / "nvidia"
        path_dirs = os.environ.get("PATH", "").split(os.pathsep)
        for sub in ("cublas", "cudnn"):
            bin_dir = nvidia / sub / "bin"
            check(bin_dir.is_dir(), f"missing {bin_dir}")
            check(str(bin_dir) in path_dirs, f"{bin_dir} was not registered by backend.transcriber")
            print(f"registered {bin_dir}")
        print(f"ctranslate2 {ctranslate2.__version__}, CUDA devices: {ctranslate2.get_cuda_device_count()}")

        from backend.diarize_process import IsolatedSpeakers

        speakers = IsolatedSpeakers(backend.main.MODELS_DIR)
        check(speakers.available(), f"speaker models missing in {backend.main.MODELS_DIR}")
        progress: list[float] = []
        turns = speakers.diarize(generated_audio(), progress.append)
        check(bool(progress), "the diarization child reported no progress")
        print(f"diarized 10 s in a child process: {len(turns)} turn(s), {len(progress)} progress report(s)")
    finally:
        for name in created:
            (app_dir / name).unlink(missing_ok=True)
        shutil.rmtree(home, ignore_errors=True)
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
