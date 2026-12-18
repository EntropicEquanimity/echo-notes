"""First-launch download of the Whisper speech model, with progress the UI can show.

faster-whisper would download the model silently the first time it is used. Here the
download is done up front with `huggingface_hub.snapshot_download` and a small tqdm
subclass that copies byte counts into a `DownloadState` the health endpoint reports.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# The same files faster_whisper.utils.download_model asks for.
_ALLOW_PATTERNS = [
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
]
# A model folder missing either of these is a half download, not something to load.
_REQUIRED_FILES = ("model.bin", "config.json", "tokenizer.json")

_lock = threading.Lock()
_sink = None


@dataclass
class DownloadState:
    active: bool = False
    done_bytes: int = 0
    total_bytes: int = 0
    error: Optional[str] = None

    def snapshot(self) -> dict:
        return {
            "active": self.active,
            "done_bytes": self.done_bytes,
            "total_bytes": self.total_bytes,
            "error": self.error,
        }


def _complete(folder: object) -> bool:
    return isinstance(folder, (str, os.PathLike)) and all(
        os.path.isfile(os.path.join(folder, name)) for name in _REQUIRED_FILES
    )


def is_cached(model_name: str) -> bool:
    """True when the whole model is already on this PC (or `model_name` is a model folder)."""
    if os.path.isdir(model_name):
        return True
    try:
        from faster_whisper import utils

        return _complete(utils.download_model(model_name, local_files_only=True))
    except Exception:
        return False


def _repo_id(model_name: str) -> str:
    from faster_whisper import utils

    # Same lookup faster-whisper does: a short name maps to a repo, anything else is a repo id.
    return utils._MODELS.get(model_name, model_name)


def _progress_class(state: DownloadState):
    """A silent tqdm subclass that reports its byte counts to `state`."""
    from tqdm.auto import tqdm

    global _sink
    if _sink is None:
        _sink = open(os.devnull, "w")

    bars: list = []

    def report() -> None:
        # Never raises: progress is cosmetic and must not break the download.
        try:
            # The "Downloading bytes" bar has no real total, so only the other byte bars count.
            counted = [
                b for b in bars if b.counts and not str(b.desc or "").startswith("Downloading")
            ]
            if not counted:
                return
            total = max(int(b.total or 0) for b in counted)
            done = max(int(b.n or 0) for b in counted)
            state.total_bytes = total
            state.done_bytes = max(0, min(done, total) if total else done)
        except Exception:
            pass

    class StateProgress(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs.pop("name", None)
            kwargs["file"] = _sink
            kwargs["disable"] = False
            super().__init__(*args, **kwargs)
            self.counts = kwargs.get("unit") == "B"
            with _lock:
                bars.append(self)
            report()

        def update(self, n=1):
            try:
                with _lock:
                    self.n += n or 0
                report()
            except Exception:
                pass
            return True

        def display(self, *args, **kwargs):
            pass

        def refresh(self, *args, **kwargs):
            report()

    return StateProgress


def download(model_name: str, state: DownloadState) -> str:
    """Download the model into the Hugging Face cache and return its folder.

    On failure `state.error` holds the reason and the exception is re-raised; an interrupted
    download resumes from the partial files the next time this is called.
    """
    state.active = True
    state.error = None
    state.done_bytes = 0
    state.total_bytes = 0
    try:
        import huggingface_hub

        folder = huggingface_hub.snapshot_download(
            _repo_id(model_name),
            allow_patterns=_ALLOW_PATTERNS,
            tqdm_class=_progress_class(state),
        )
        if state.total_bytes:
            state.done_bytes = state.total_bytes
        return folder
    except Exception as exc:
        state.error = str(exc) or exc.__class__.__name__
        logger.warning("Could not download the speech model '%s': %s", model_name, exc)
        raise
    finally:
        state.active = False
