"""Deciding when the app has been closed: no page connected for a while, after there had been one."""
from __future__ import annotations

import time
from typing import Callable

IDLE_SECONDS = 10.0  # long enough for a page reload
IDLE_RECORDING_SECONDS = 30.0


class IdleShutdown:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._had_client = False
        self._empty_since: float | None = None

    def should_exit(self, clients: int, recording: bool) -> bool:
        if clients:
            self._had_client = True
            self._empty_since = None
            return False
        if not self._had_client:
            return False
        now = self._clock()
        if self._empty_since is None:
            self._empty_since = now
        grace = IDLE_RECORDING_SECONDS if recording else IDLE_SECONDS
        return now - self._empty_since >= grace
