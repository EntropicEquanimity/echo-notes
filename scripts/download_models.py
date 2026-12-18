"""Fetch the speech and speaker models Echo Notes needs (safe to re-run)."""
from __future__ import annotations

import argparse
import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SEGMENTATION = "sherpa-onnx-pyannote-segmentation-3-0"
EMBEDDING = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"

# SHA-256 of every file fetched from the sherpa-onnx releases. These files ship inside the
# installer, so a download that differs (tampered with, or replaced upstream) must never be used.
# Taken from fresh downloads on 2026-12-18; they matched the models the app was tested with.
SHA256 = {
    EMBEDDING: "53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b",
    f"{SEGMENTATION}.tar.bz2": "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488",
}


class ModelHashError(RuntimeError):
    """A downloaded model is not the file that was pinned."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"have {dest.name}")
        return
    expected = SHA256.get(dest.name)
    if expected is None:
        raise ModelHashError(f"No pinned SHA-256 for {dest.name}; add it to SHA256 in {Path(__file__).name}.")
    print(f"downloading {dest.name} ...")
    partial = dest.with_name(dest.name + ".part")
    try:
        urllib.request.urlretrieve(url, partial)
        actual = sha256_of(partial)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    if actual != expected:
        partial.unlink(missing_ok=True)
        raise ModelHashError(
            f"SHA-256 mismatch for {dest.name} from {url}: got {actual}, expected {expected}. "
            "The download was deleted and not used. Run again; if it keeps failing, the file "
            "upstream has changed and must be checked before its new hash is pinned."
        )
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


def cli(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        main(dest=args.dest, whisper=args.whisper)
    except ModelHashError as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    cli()
