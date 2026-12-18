"""The public recordings the evaluation is run on: fetched into evals/data, never committed."""
from __future__ import annotations

import http.client
import itertools
import json
import ssl
import tarfile
import time
import urllib.error
import urllib.request
import wave
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, TypeVar

import numpy as np

from backend.transcriber import WhisperTranscriber
from evals import metrics

DATA_DIR = Path(__file__).resolve().parent / "data"
FLEURS_CODES = {"en": "en_us", "zh": "cmn_hans_cn", "tl": "fil_ph"}
FLEURS_URL = (
    "https://huggingface.co/datasets/google/fleurs/resolve/"
    "70bb2e84b976b7e960aa89f1c648e09c59f894dd/data"
)
AMI_SERIES = ("ES2004", "IS1009", "TS3003", "EN2002")  # the standard AMI test split, 4 people each
AMI_AUDIO_URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus"
AMI_RTTM_URL = (
    "https://raw.githubusercontent.com/BUTSpeechFIT/AMI-diarization-setup/"
    "2509d8933721023fab4def2618aabd5c28eb82e9/only_words/rttms/test"
)
SAMPLE_RATE = 16000
SPEECH_RMS = 0.05  # about -26 dBFS, an ordinary speaking level
_BLOCK = 1 << 20
_NETWORK_ERRORS = (
    urllib.error.URLError,
    ConnectionError,
    TimeoutError,
    ssl.SSLError,
    http.client.HTTPException,
)
T = TypeVar("T")


@dataclass(frozen=True)
class Clip:
    id: str
    path: Path
    text: str


def _open(url: str):
    """The only function that touches the network."""
    return urllib.request.urlopen(url, timeout=60)


def _retry(name: str, action: Callable[[], T], attempts: int) -> T:
    """The AMI mirror often answers 503 for a while, so wait it out. A 4xx will not change."""
    for attempt in itertools.count(1):
        try:
            return action()
        except _NETWORK_ERRORS as exc:
            refused = isinstance(exc, urllib.error.HTTPError) and exc.code < 500
            if refused or attempt >= attempts:
                raise
            wait = min(60, 2**attempt)
            print(f"  {name}: {exc}; retrying in {wait} s", flush=True)
            time.sleep(wait)


def download(url: str, dest: Path, attempts: int = 30) -> Path:
    """Fetch a file once. It gets its final name only when it has arrived in full."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")

    def fetch() -> None:
        with _open(url) as response:
            expected = int(response.headers.get("Content-Length") or 0)
            done = shown = 0
            with part.open("wb") as out:
                while block := response.read(_BLOCK):
                    out.write(block)
                    done += len(block)
                    if expected and done * 10 // expected > shown:
                        shown = done * 10 // expected
                        print(f"  {dest.name}: {shown * 10}% of {expected / 1e6:.0f} MB", flush=True)
        if expected and done != expected:
            raise ConnectionError(f"got {done} of {expected} bytes")
        part.replace(dest)

    try:
        _retry(dest.name, fetch, attempts)
    finally:
        part.unlink(missing_ok=True)
    return dest


def _save(path: Path, data: bytes) -> None:
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    part.replace(path)


def _take_clips(code: str, count: int, folder: Path) -> list[dict]:
    """Read the archive only as far as needed. Members are written by bare name, never by path."""
    tsv = download(f"{FLEURS_URL}/{code}/test.tsv", folder / "test.tsv")
    rows: dict[str, tuple[str, str]] = {}  # file name -> sentence id, text
    for line in tsv.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            sentence, file_name, text = line.split("\t")[:3]
            rows[file_name] = (sentence, text)
    wanted = min(count, len({sentence for sentence, _ in rows.values()}))

    def stream() -> list[dict]:
        taken: list[dict] = []
        seen: set[str] = set()
        try:
            with _open(f"{FLEURS_URL}/{code}/audio/test.tar.gz") as response:
                with tarfile.open(fileobj=response, mode="r|gz") as archive:
                    for member in archive:
                        name = Path(member.name).name
                        if not member.isreg() or name not in rows or rows[name][0] in seen:
                            continue
                        sentence, text = rows[name]
                        _save(folder / name, archive.extractfile(member).read())
                        seen.add(sentence)
                        taken.append({"id": sentence, "file": name, "text": text})
                        if len(taken) % 10 == 0 or len(taken) == wanted:
                            print(f"  {code}: {len(taken)}/{wanted} clips", flush=True)
                        if len(taken) == wanted:
                            return taken
        except (tarfile.TarError, zlib.error, EOFError) as exc:
            raise ConnectionError(f"archive cut short: {exc}") from exc
        # A connection lost between two files looks like the end of the archive
        raise ConnectionError(f"archive ended after {len(taken)} of {wanted} clips")

    return _retry(f"{code} audio", stream, attempts=30)


def fleurs(lang: str, count: int, data_dir: Path = DATA_DIR) -> list[Clip]:
    """The first `count` sentences of a test split, so a small run is a prefix of a large one."""
    code = FLEURS_CODES[lang]
    folder = Path(data_dir) / "fleurs" / code
    manifest = folder / "manifest.json"
    taken = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else []
    if len(taken) < count or not all((folder / row["file"]).exists() for row in taken[:count]):
        taken = _take_clips(code, count, folder)
        _save(manifest, json.dumps(taken, ensure_ascii=False, indent=1).encode("utf-8"))
    return [Clip(row["id"], folder / row["file"], row["text"]) for row in taken[:count]]


def read_rttm(text: str) -> list[metrics.Segment]:
    """Reference speaker times: SPEAKER file 1 start duration <NA> <NA> name ..."""
    segments: list[metrics.Segment] = []
    for line in text.splitlines():
        fields = line.split()
        if fields[:1] == ["SPEAKER"]:
            start = float(fields[3])
            segments.append((start, start + float(fields[4]), fields[7]))
    return segments


def ami(meeting: str, data_dir: Path = DATA_DIR) -> tuple[Path, list[metrics.Segment]]:
    """One meeting's headset mix, and who spoke when."""
    folder = Path(data_dir) / "ami"
    audio_name = f"{meeting}.Mix-Headset.wav"
    audio = download(f"{AMI_AUDIO_URL}/{meeting}/audio/{audio_name}", folder / audio_name)
    rttm = download(f"{AMI_RTTM_URL}/{meeting}.rttm", folder / f"{meeting}.rttm")
    return audio, read_rttm(rttm.read_text(encoding="utf-8"))


def read_audio(path: Path) -> np.ndarray:
    """16 kHz mono float32, decoded as the app decodes a saved recording."""
    audio, _ = WhisperTranscriber._decode_audio_file_16k(str(path))
    return audio


def write_wav(path: Path, audio: np.ndarray) -> None:
    """16 kHz mono int16, the format the app saves a meeting in."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(np.clip(audio * 32767.0, -32768, 32767).astype(np.int16).tobytes())


def level(audio: np.ndarray, target: float = SPEECH_RMS) -> np.ndarray:
    """Bring speech to one loudness. FLEURS files differ by tens of decibels, and the app's live
    pass ignores anything under a fixed loudness, so a quiet file would test nothing but that."""
    frame = SAMPLE_RATE // 50  # 20 ms
    frames = audio[: len(audio) // frame * frame].reshape(-1, frame)
    if not len(frames) or not frames.any():
        return audio
    rms = np.sqrt(np.mean(np.square(frames), axis=1))
    speech = rms[rms >= rms.max() * 0.1]  # pauses must not count towards the loudness
    gain = min(target / np.sqrt(np.mean(np.square(speech))), 0.99 / np.abs(audio).max())
    return (audio * gain).astype(np.float32)


def join(clips: list[np.ndarray], gap_seconds: float) -> np.ndarray:
    """Clips one after another with silence between them."""
    gap = np.zeros(int(round(gap_seconds * SAMPLE_RATE)), dtype=np.float32)
    pieces = [piece for clip in clips for piece in (gap, clip)][1:]
    return np.concatenate(pieces).astype(np.float32)


def trim_silence(
    audio: np.ndarray, threshold: float = 0.005, keep_seconds: float = 0.05
) -> np.ndarray:
    """Cut the silence at both ends, so a language switch has exactly the pause asked for."""
    frame = SAMPLE_RATE // 50  # 20 ms
    loud = [
        start
        for start in range(0, len(audio), frame)
        if np.sqrt(np.mean(np.square(audio[start : start + frame]))) >= threshold
    ]
    if not loud:  # a very quiet recording is better whole than gone
        return audio
    keep = int(round(keep_seconds * SAMPLE_RATE))
    return audio[max(0, loud[0] - keep) : loud[-1] + frame + keep]
