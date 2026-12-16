"""Fetch the speech and speaker models Echo Notes needs (safe to re-run)."""
from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SEGMENTATION = "sherpa-onnx-pyannote-segmentation-3-0"
EMBEDDING = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"have {dest.name}")
        return
    print(f"downloading {dest.name} ...")
    partial = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, partial)
    partial.replace(dest)


def main() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    fetch(f"{RELEASES}/speaker-recongition-models/{EMBEDDING}", MODELS_DIR / EMBEDDING)
    if not (MODELS_DIR / SEGMENTATION / "model.onnx").exists():
        archive = MODELS_DIR / f"{SEGMENTATION}.tar.bz2"
        fetch(f"{RELEASES}/speaker-segmentation-models/{archive.name}", archive)
        with tarfile.open(archive, "r:bz2") as tar:
            tar.extractall(MODELS_DIR, filter="data")
        archive.unlink()

    from faster_whisper import download_model

    print("downloading Whisper large-v3-turbo ...")
    download_model("large-v3-turbo")
    print("done")


if __name__ == "__main__":
    main()
