from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.json"
DEFAULT_NOTES_DIR = Path.home() / "Documents" / "EchoNotes"
CONFIG_VERSION = 2


class AppSettings(BaseModel):
    notes_dir: str = Field(default_factory=lambda: str(DEFAULT_NOTES_DIR))
    whisper_model: str = "large-v3-turbo"
    whisper_device: str = "auto"  # "auto" | "cuda" | "cpu"
    whisper_language: str = "auto"  # "auto" | "en" | etc.
    spoken_languages: list[str] = Field(default_factory=lambda: ["en", "tl", "zh"])
    chinese_script: str = "traditional"  # "traditional" | "simplified"
    config_version: int = CONFIG_VERSION
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "gemma2:9b"
    capture_system: bool = True
    capture_mic: bool = True
    system_device_index: Optional[int] = None
    mic_device_index: Optional[int] = None
    vad_threshold: float = 0.008
    silence_duration: float = 1.1
    max_chunk_duration: float = 14.0
    auto_summarize: bool = True
    default_template: str = "meeting"
    save_audio: bool = False
    # Reserved hook for future screen / slide visual capture
    future_visual_capture_enabled: bool = False


def load_settings() -> AppSettings:
    if CONFIG_PATH.exists():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            settings = AppSettings(**data)
            if "config_version" not in data:
                # Configs from before v2 used an English-only speech model
                settings.whisper_model = AppSettings().whisper_model
                save_settings(settings)
        except Exception:
            settings = AppSettings()
    else:
        settings = AppSettings()
        save_settings(settings)

    # Ensure notes directory exists
    Path(settings.notes_dir).mkdir(parents=True, exist_ok=True)
    return settings


def save_settings(settings: AppSettings) -> AppSettings:
    Path(settings.notes_dir).mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(
        json.dumps(settings.model_dump(), indent=2),
        encoding="utf-8",
    )
    return settings
