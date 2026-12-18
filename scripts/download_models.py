"""Fetch the speech and speaker models Echo Notes needs (safe to re-run)."""
from __future__ import annotations

import argparse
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest", type=Path, default=None,
        help="folder for the speaker models (default: the project's models folder)",
    )
    parser.add_argument(
        "--no-whisper", dest="whisper", action="store_false",
        help="skip the Whisper speech model (the app fetches it on first launch)",
    )
    return parser.parse_args(argv)


def main(dest: Path | None = None, whisper: bool = True) -> None:
    models_dir = dest if dest is not None else MODELS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)
    fetch(f"{RELEASES}/speaker-recongition-models/{EMBEDDING}", models_dir / EMBEDDING)
    if not (models_dir / SEGMENTATION / "model.onnx").exists():
        archive = models_dir / f"{SEGMENTATION}.tar.bz2"
        fetch(f"{RELEASES}/speaker-segmentation-models/{archive.name}", archive)
        with tarfile.open(archive, "r:bz2") as tar:
            tar.extractall(models_dir, filter="data")
        archive.unlink()

    if whisper:
        from faster_whisper import download_model

        print("downloading Whisper large-v3-turbo ...")
        download_model("large-v3-turbo")
    print("done")


if __name__ == "__main__":
    _args = parse_args()
    main(dest=_args.dest, whisper=_args.whisper)
