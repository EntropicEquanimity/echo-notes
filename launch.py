"""Launch Echo Notes backend and open a clean standalone desktop app window."""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

HOST = "127.0.0.1"
PORT = int(os.environ.get("ECHO_NOTES_PORT", "8765"))
URL = f"http://{HOST}:{PORT}"
WINDOW_URL = f"{URL}/?v=2"  # skips the page that older versions left in the browser cache
PROJECT_ROOT = Path(__file__).resolve().parent


def _ensure_headless_streams() -> None:
    """When launched via pythonw.exe, stdout/stderr are None; redirect them to a log file."""
    if sys.stdout is None or sys.stderr is None:
        log_path = PROJECT_ROOT / "echo_notes.log"
        log_file = open(log_path, "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = log_file
        if sys.stderr is None:
            sys.stderr = log_file


def _port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.4)
        return s.connect_ex((host, port)) == 0


def _find_chromium_app_browser() -> str | None:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge"),
        shutil.which("chrome"),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return str(c)
    return None


def _open_window_when_ready() -> None:
    for _ in range(50):
        if _port_open(HOST, PORT):
            break
        time.sleep(0.2)

    browser = _find_chromium_app_browser()
    if browser:
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            subprocess.Popen(
                [browser, f"--app={WINDOW_URL}", "--window-size=1280,820"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            return
        except Exception:
            pass
    webbrowser.open(WINDOW_URL)


def main() -> None:
    _ensure_headless_streams()

    if _port_open(HOST, PORT):
        print(f"Echo Notes is already running at {URL} — opening window...")
        _open_window_when_ready()
        return

    print(f"Starting Echo Notes at {URL} ...")
    if "--no-browser" not in sys.argv:
        threading.Thread(target=_open_window_when_ready, daemon=True).start()

    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host=HOST,
        port=PORT,
        log_level="info",
        use_colors=False,
    )


if __name__ == "__main__":
    main()
