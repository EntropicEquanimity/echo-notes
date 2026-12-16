"""The local AI server Echo Notes may start itself, and the Windows job object that owns processes."""
from __future__ import annotations

import ctypes
import logging
import os
import re
import subprocess
import threading
import time
from ctypes import wintypes
from pathlib import Path
from typing import Optional
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger("echo_notes.llm_server")

READY_TIMEOUT = 600.0  # a large model read from a cold disk can take several minutes
POLL_SECONDS = 0.5

_WINDOWS = os.name == "nt"
# No console window, and frozen until it is in its job, so no child of it can slip out
SPAWN_FLAGS = (getattr(subprocess, "CREATE_NO_WINDOW", 0) | 0x4) if _WINDOWS else 0


class ServerError(RuntimeError):
    """The local AI server could not be started."""


if _WINDOWS:

    class _BasicLimits(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class _ExtendedLimits(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", _BasicLimits),
            ("IoInfo", ctypes.c_uint64 * 6),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    class _Accounting(ctypes.Structure):
        _fields_ = [
            ("Times", ctypes.c_int64 * 4),
            ("TotalPageFaultCount", wintypes.DWORD),
            ("TotalProcesses", wintypes.DWORD),
            ("ActiveProcesses", wintypes.DWORD),
            ("TotalTerminatedProcesses", wintypes.DWORD),
        ]

    _kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _ntdll = ctypes.WinDLL("ntdll")
    _kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    _kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    _kernel32.SetInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD
    ]
    _kernel32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p
    ]
    _kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    _kernel32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
    _kernel32.OpenProcess.restype = wintypes.HANDLE
    _kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    _kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    _ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]


class KillJob:
    """Processes that die together: on close(), or when Echo Notes itself ends in any way."""

    def __init__(self) -> None:
        self._handle = None
        if not _WINDOWS:
            return
        self._handle = _kernel32.CreateJobObjectW(None, None)
        if not self._handle:
            logger.warning("Could not create a job object (error %s)", ctypes.get_last_error())
            return
        limits = _ExtendedLimits()
        limits.BasicLimitInformation.LimitFlags = 0x2000  # KILL_ON_JOB_CLOSE
        if not _kernel32.SetInformationJobObject(
            self._handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)
        ):
            logger.warning("Could not set up a job object (error %s)", ctypes.get_last_error())

    def adopt(self, pid: int) -> None:
        """Put a process started with SPAWN_FLAGS into the job, then let it run."""
        if not _WINDOWS or not pid:
            return
        # terminate, set quota, suspend/resume
        process = _kernel32.OpenProcess(0x0001 | 0x0100 | 0x0800, False, pid)
        if not process:
            logger.warning("Could not open process %s (error %s)", pid, ctypes.get_last_error())
            return
        try:
            if not self._handle or not _kernel32.AssignProcessToJobObject(self._handle, process):
                logger.warning("Process %s is not in a job object", pid)
        finally:
            _ntdll.NtResumeProcess(process)
            _kernel32.CloseHandle(process)

    def active(self) -> int:
        """How many of its processes are still running."""
        if not self._handle:
            return 0
        info = _Accounting()
        if not _kernel32.QueryInformationJobObject(
            self._handle, 1, ctypes.byref(info), ctypes.sizeof(info), None
        ):
            return 0
        return int(info.ActiveProcesses)

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle:
            _kernel32.TerminateJobObject(handle, 1)
            _kernel32.CloseHandle(handle)


def is_loopback(url: str) -> bool:
    return (urlsplit(url).hostname or "") in ("127.0.0.1", "localhost", "::1")


def _split_program(command: str) -> tuple[str, str]:
    """The program and the rest of a start command, allowing an unquoted path with spaces."""
    if command.startswith('"'):
        end = command.find('"', 1)
        if end > 0:
            return command[1:end], command[end + 1 :].strip()
    if Path(command).is_file():
        return command, ""
    match = re.match(r"(.*?\.(?:cmd|bat|exe))(?:\s+(.*))?$", command, re.IGNORECASE)
    if match:
        return match.group(1), (match.group(2) or "").strip()
    program, _, rest = command.partition(" ")
    return program, rest.strip()


def command_line(command: str) -> tuple[str, Optional[str]]:
    """The command line to run a start command with, and the folder to run it in."""
    program, rest = _split_program(command)
    folder = str(Path(program).parent) if Path(program).is_file() else None
    if program.lower().endswith((".cmd", ".bat")):
        shell = os.environ.get("COMSPEC", "cmd.exe")
        # /s strips the outer quotes and leaves the inner ones around the script's path
        return f'"{shell}" /d /s /c ""{program}" {rest}"', folder
    return f'"{program}" {rest}'.strip(), folder


class LlamaServer:
    """An OpenAI-compatible server at `url`, started with `command` if nothing answers there."""

    def __init__(self, command: str, url: str) -> None:
        self.command = command.strip()
        self.url = url.rstrip("/")
        self._lock = threading.Lock()
        self._process: Optional[subprocess.Popen] = None
        self._job: Optional[KillJob] = None
        self._closed = threading.Event()

    def status(self) -> str:
        """"ready", "loading" or "down"."""
        try:
            response = httpx.get(
                f"{self.url}/models", timeout=2.0, trust_env=not is_loopback(self.url)
            )
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.UnsupportedProtocol, httpx.InvalidURL):
            return "down"
        except httpx.HTTPError:
            return "loading"  # something is there but too busy to answer
        return "loading" if response.status_code == 503 else "ready"

    def _running(self) -> bool:
        if self._process is None:
            return False
        if self._process.poll() is None:
            return True
        return bool(self._job and self._job.active())  # a launcher that left the server behind

    def _start(self) -> None:
        if self._job:
            self._job.close()
        line, folder = command_line(self.command)
        self._job = KillJob()
        try:
            self._process = subprocess.Popen(
                line,
                cwd=folder,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=SPAWN_FLAGS,
            )
        except OSError as exc:
            raise ServerError(f"Could not run the server start command: {exc}") from exc
        self._job.adopt(self._process.pid)
        logger.info("Started the local AI server.")

    def ensure(self) -> None:
        """Wait until a server answers at `url`, starting ours if nothing is there. Blocks.

        With no start command and nothing there, returns at once; the request will report it.
        """
        with self._lock:
            state = self.status()
            if state == "down" and self.command and not self._running():
                if self._closed.is_set():
                    raise ServerError("The local AI server was stopped.")
                self._start()

        deadline = time.monotonic() + READY_TIMEOUT
        while state != "ready":
            if state == "down":
                if not self.command:
                    return
                if not self._running():
                    raise ServerError("The local AI server stopped before it was ready.")
            if time.monotonic() > deadline:
                raise ServerError("The local AI server did not become ready in time.")
            if self._closed.wait(POLL_SECONDS):
                raise ServerError("The local AI server was stopped.")
            state = self.status()

    def stop(self) -> None:
        """Kill what ensure() started, children and all. A server that was already there is left."""
        self._closed.set()
        with self._lock:
            job, self._job = self._job, None
            process, self._process = self._process, None
        if job is None:
            return
        job.close()
        if process is not None:
            try:
                process.kill()
                process.wait(5)
            except (OSError, subprocess.TimeoutExpired):
                logger.warning("The local AI server did not stop", exc_info=True)
