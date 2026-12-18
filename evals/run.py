"""Measure Echo Notes' quality and speed on public recordings, through the app's own code.

    python evals/run.py --quick    a few minutes: shows that everything works
    python evals/run.py --full     the numbers worth quoting, on an NVIDIA GPU

Results go to evals/results/ and are rewritten after every section.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from datetime import date
from importlib import metadata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if not __package__:  # started as a script: import from the repo, not from beside this file
    sys.path[0] = str(ROOT)

from backend.diarize_process import IsolatedSpeakers
from backend.redo import DEFAULT_SPEAKERS
from backend.speakers import VoiceStore, fit_to_count
from evals import datasets, metrics, pipeline, report

RESULTS_DIR = ROOT / "evals" / "results"
WORK_DIR = datasets.DATA_DIR / "work"
README = ROOT / "README.md"
SAMPLE_RATE = datasets.SAMPLE_RATE
SECTIONS = ("transcription", "codeswitch", "diarization", "memory", "speed")
LANGUAGES = ("en", "zh", "tl")
CLIP_GAP = 1.5  # seconds between sentences of a joined recording
SWITCH_PAIRS = (("en", "zh"), ("en", "tl"))
SWITCH_PAUSES = (0.3, 1.5)
ITEM_GAP = 3.0
SCORINGS = {"strict": {}, "forgiving": {"collar": 0.25, "skip_overlap": True}}


@dataclass(frozen=True)
class Sizes:
    clips: int  # FLEURS sentences per language
    per_recording: int
    switch_items: int  # per language pair
    series: tuple[str, ...]  # AMI
    meetings: str  # which of each series: the first enrols, the others test
    minutes: float | None  # of each meeting; None for all of it
    cpu_clips: int  # English sentences for the CPU speed sample


SIZES = {
    "quick": Sizes(3, 3, 1, ("ES2004",), "ab", 4, 3),
    "full": Sizes(100, 20, 20, datasets.AMI_SERIES, "ab", None, 10),
}


def _timed(action):
    start = time.perf_counter()
    result = action()
    return result, time.perf_counter() - start


class _Timing:
    """Seconds of processing and seconds of audio, added up across recordings."""

    def __init__(self) -> None:
        self.seconds = self.audio_seconds = 0.0

    def add(self, seconds: float, audio) -> None:
        self.seconds += seconds
        self.audio_seconds += len(audio) / SAMPLE_RATE

    def result(self) -> dict:
        return {
            "seconds": round(self.seconds, 2),
            "audio_seconds": round(self.audio_seconds, 1),
            "rtf": self.seconds / self.audio_seconds,
        }


def _pooled(scores: list[dict]) -> dict:
    """One rate over all the meetings: summed errors over summed speech."""
    summed = {k: sum(s[k] for s in scores) for k in ("missed", "false_alarm", "confusion", "total")}
    errors = summed["missed"] + summed["false_alarm"] + summed["confusion"]
    return {"der": errors / summed["total"] if summed["total"] else None, **summed}


def _speech(clip) -> np.ndarray:
    return datasets.level(datasets.read_audio(clip.path))


def _new_store(name: str) -> VoiceStore:
    """An empty voice memory: one left by an earlier run would already know the voices."""
    path = WORK_DIR / f"{name}.json"
    path.unlink(missing_ok=True)
    return VoiceStore(path)


class Evaluation:
    """One run's settings and models, with one method per section of the results."""

    def __init__(self, sizes: Sizes, cfg, transcriber, speakers) -> None:
        self.sizes = sizes
        self.cfg = cfg
        self.transcriber = transcriber
        self.speakers = speakers
        self.live = _Timing()
        self.careful = _Timing()
        self.separation = _Timing()
        self._turns: dict = {}  # per meeting, so it is told apart only once

    def _passes(self, recording, name: str, transcriber, cfg, live: _Timing, careful: _Timing):
        """Both transcripts of one recording, timed."""
        wav = WORK_DIR / f"{name}.wav"
        datasets.write_wav(wav, recording)
        print(f"  {name}: {len(recording) / SAMPLE_RATE:.0f} s of audio", flush=True)
        rough, seconds = _timed(lambda: pipeline.live_pass(recording, transcriber, cfg))
        live.add(seconds, recording)
        final, seconds = _timed(
            lambda: pipeline.careful_pass(wav, transcriber, self.speakers, cfg, WORK_DIR)
        )
        careful.add(seconds, recording)
        return rough, final

    def transcription(self) -> dict:
        section = {}
        for lang in LANGUAGES:
            unit = "char" if lang == "zh" else "word"
            clips = datasets.fleurs(lang, self.sizes.clips)
            refs: list[str] = []
            rough: list[str] = []
            final: list[str] = []
            untouched: list[str] = []  # the live pass on the files as published
            audio_seconds = 0.0
            for first in range(0, len(clips), self.sizes.per_recording):
                group = clips[first : first + self.sizes.per_recording]
                published = [datasets.read_audio(c.path) for c in group]
                recording = datasets.join([datasets.level(a) for a in published], CLIP_GAP)
                as_published = datasets.join(published, CLIP_GAP)
                untouched.append(pipeline.live_pass(as_published, self.transcriber, self.cfg))
                live, careful = self._passes(
                    recording,
                    f"{lang}-{len(refs)}",
                    self.transcriber,
                    self.cfg,
                    self.live,
                    self.careful,
                )
                refs.append(" ".join(c.text for c in group))
                rough.append(live)
                final.append(careful)
                audio_seconds += len(recording) / SAMPLE_RATE
            section[lang] = {
                "unit": unit,
                "clips": len(clips),
                "recordings": len(refs),
                "audio_seconds": round(audio_seconds, 1),
                "live": metrics.error_rate(refs, rough, unit),
                "careful": metrics.error_rate(refs, final, unit),
                "live_as_published": metrics.error_rate(refs, untouched, unit),
            }
        return section

    def codeswitch(self) -> list[dict]:
        rows = []
        for pair in SWITCH_PAIRS:
            clips = [datasets.fleurs(lang, self.sizes.clips) for lang in pair]
            for pause in SWITCH_PAUSES:
                items = []
                texts = []
                for k, both in enumerate(list(zip(*clips))[: self.sizes.switch_items]):
                    if k % 2:  # each language opens half the items
                        both = both[::-1]
                    spoken = [datasets.trim_silence(_speech(c)) for c in both]
                    items.append(datasets.join(spoken, pause))
                    texts.extend(c.text for c in both)
                recording = datasets.join(items, ITEM_GAP)
                # Not part of the speed figures, which come from the plain recordings
                live, careful = self._passes(
                    recording,
                    f"switch-{'-'.join(pair)}-{pause}",
                    self.transcriber,
                    self.cfg,
                    _Timing(),
                    _Timing(),
                )
                ref = [" ".join(texts)]
                rows.append(
                    {
                        "pair": "+".join(pair),
                        "pause_seconds": pause,
                        "items": len(items),
                        "audio_seconds": round(len(recording) / SAMPLE_RATE, 1),
                        "live": metrics.error_rate(ref, [live], "mixed"),
                        "careful": metrics.error_rate(ref, [careful], "mixed"),
                    }
                )
        return rows

    def _meeting(self, name: str):
        """(audio, reference speaker times, turns found) of one AMI meeting."""
        path, ref = datasets.ami(name)
        audio = datasets.read_audio(path)
        if self.sizes.minutes is not None:
            limit = self.sizes.minutes * 60
            audio = audio[: int(limit * SAMPLE_RATE)]
            ref = [(start, min(end, limit), who) for start, end, who in ref if start < limit]
        if name not in self._turns:
            print(f"  {name}: telling speakers apart in {len(audio) / SAMPLE_RATE:.0f} s", flush=True)
            turns, seconds = _timed(lambda: pipeline.diarize(audio, self.speakers))
            self.separation.add(seconds, audio)
            self._turns[name] = turns
        return audio, ref, self._turns[name]

    def diarization(self) -> dict:
        rows = []
        for name in (s + m for s in self.sizes.series for m in self.sizes.meetings):
            audio, ref, turns = self._meeting(name)
            people = len({who for _, _, who in ref})
            redone = fit_to_count(audio, turns, self.speakers.embed, people)
            row = {
                "meeting": name,
                "audio_seconds": round(len(audio) / SAMPLE_RATE, 1),
                "speakers": people,
                "found": len({t.cluster for t in turns}),
                "found_redo": len({t.cluster for t in redone}),
            }
            for variant, found in (("app", turns), ("redo", redone)):
                hyp = [(t.start, t.end, str(t.cluster)) for t in found]
                row[variant] = {
                    scoring: metrics.diarization_error(ref, hyp, **options)
                    for scoring, options in SCORINGS.items()
                }
            rows.append(row)
        overall = {
            variant: {s: _pooled([row[variant][s] for row in rows]) for s in SCORINGS}
            for variant in ("app", "redo")
        }
        return {"meetings": rows, "overall": overall}

    def _labels(self, audio, ref, turns, store):
        """The label the app gave each person, with its voices and suggestions."""
        pieces, voices, suggestions = pipeline.label_meeting(
            audio, turns, self.transcriber, self.speakers, store
        )
        # With no turns at all the app names the channel, which is nobody being told apart
        told_apart = [p for p in pieces if p[2] != DEFAULT_SPEAKERS["system"]]
        return metrics.main_labels(ref, told_apart), voices, suggestions

    def memory(self) -> dict:
        """Remember the people of each series' first meeting, then look for them in the others."""
        series = self.sizes.series
        everyone = _new_store("memory-all")
        others = {name: _new_store(f"memory-without-{name}") for name in series}
        empty = _new_store("empty-speakers")
        enrolled: set[str] = set()
        not_enrolled = 0
        for name in series:
            labels, voices, _ = self._labels(*self._meeting(name + self.sizes.meetings[0]), empty)
            for person, label in labels.items():
                if label not in voices:
                    not_enrolled += 1
                    continue
                enrolled.add(person)
                # As naming a voice in the app does
                for store in [everyone, *(others[o] for o in series if o != name)]:
                    store.remember(person, voices[label])

        known: list[str] = []
        unknown: list[str] = []
        for name in series:
            for letter in self.sizes.meetings[1:]:
                meeting = self._meeting(name + letter)
                for store, outcomes, remembered in (
                    (everyone, known, True),
                    (others[name], unknown, False),
                ):
                    labels, _, suggestions = self._labels(*meeting, store)
                    outcomes.extend(
                        metrics.memory_outcome(person, label, suggestions.get(label), remembered)
                        for person, label in labels.items()
                        if not remembered or person in enrolled
                    )
        return {
            "known": metrics.tally(known),
            "unknown": metrics.tally(unknown),
            "enrolled": len(enrolled),
            "not_enrolled": not_enrolled,
            "series": list(series),
            "unknown_store_sizes": [len(others[name].list()) for name in series],
        }

    def speed(self) -> dict:
        device = self.transcriber.status["device"]
        runs = [
            {
                "device": device,
                "live": self.live.result(),
                "careful": self.careful.result(),
                "diarization": self.separation.result(),
            }
        ]
        if device == "cuda":
            runs.append(self._cpu_speed())
        return {"runs": runs}

    def _cpu_speed(self) -> dict:
        transcriber = pipeline.load_transcriber("cpu", self.cfg.whisper_model)
        # The transcriber reloads for the device in the settings, so they must say CPU too
        cfg = self.cfg.model_copy(update={"whisper_device": "cpu"})
        clips = datasets.fleurs("en", self.sizes.cpu_clips)
        recording = datasets.join([_speech(c) for c in clips], CLIP_GAP)
        live, careful = _Timing(), _Timing()
        self._passes(recording, "cpu-speed", transcriber, cfg, live, careful)
        return {
            "device": "cpu",
            "live": live.result(),
            "careful": careful.result(),
            "diarization": None,  # already on the CPU in the other row
        }


def _git(*args: str) -> str:
    try:
        done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip()


def _hardware() -> dict:
    """What the speed figures depend on. No computer or user names."""
    cpu = platform.processor() or platform.machine()
    if sys.platform == "win32":
        import ctypes
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as handle:
            cpu = winreg.QueryValueEx(handle, "ProcessorNameString")[0].strip()
        kilobytes = ctypes.c_ulonglong()
        ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kilobytes))
        ram_gb = round(kilobytes.value / 1024**2)
    else:
        ram_gb = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3)
    try:
        query = "--query-gpu=name,memory.total,driver_version"
        gpus = subprocess.run(
            ["nvidia-smi", query, "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        gpus = ""
    cards = [line.split(", ") for line in gpus.splitlines()]
    gpu = "; ".join(f"{name} ({memory}, driver {driver})" for name, memory, driver in cards)
    return {
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu": cpu,
        "ram_gb": ram_gb,
        "gpu": gpu or None,
    }


def _public(model: str) -> str:
    """A model given as a folder is recorded by its name only."""
    return Path(model).name if Path(model).exists() else model


def _revision(model: str) -> str | None:
    """Which snapshot of the Whisper model was loaded; looked up without the network."""
    if Path(model).exists():
        return None
    from faster_whisper.utils import download_model

    try:
        return Path(download_model(model, local_files_only=True)).name
    except Exception:
        logging.getLogger("echo_notes.evals").warning("Unknown model revision", exc_info=True)
        return None


def _command(args) -> str:
    """The command that reproduces the run, without the folders of this computer."""
    parts = ["python evals/run.py", f"--{args.mode}", "--device", args.device]
    parts += ["--model", _public(args.model)]
    if args.models_dir != ROOT / "models":
        parts += ["--models-dir", "<dir>"]
    if args.meetings:
        parts += ["--meetings", args.meetings]
    if args.only:
        parts += ["--only", ",".join(args.only)]
    return " ".join(parts)


def _describe(args, cfg, transcriber, speakers) -> dict:
    """Everything a table has to state about how its numbers were made."""
    model_files = (speakers._seg_path, speakers._emb_path)
    return {
        "date": date.today().isoformat(),
        "mode": args.mode,
        "complete": False,
        "command": _command(args),
        "app_commit": _git("rev-parse", "HEAD") or "unknown",
        "app_dirty": bool(_git("status", "--porcelain", "--", ".", ":(exclude)evals/results")),
        "device": transcriber.status["device"],
        "hardware": _hardware(),
        "versions": {
            "python": platform.python_version(),
            "faster_whisper": metadata.version("faster-whisper"),
            "ctranslate2": metadata.version("ctranslate2"),
            "sherpa_onnx": metadata.version("sherpa-onnx"),
            "whisper_model": _public(args.model),
            "whisper_revision": _revision(args.model),
            "speaker_models": {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest()[:12] for path in model_files
            },
        },
        "settings": {"languages": cfg.spoken_languages, "chinese_script": cfg.chinese_script},
        "sections": {},
    }


def _save(results: dict, stem: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    files = {
        ".json": json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        ".md": report.markdown(results),
    }
    for suffix, text in files.items():
        path = RESULTS_DIR / (stem + suffix)
        part = path.with_name(path.name + ".tmp")
        part.write_text(text, encoding="utf-8")
        part.replace(path)


def _sections(value: str) -> list[str]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    unknown = sorted(set(names) - set(SECTIONS))
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"choose from {', '.join(SECTIONS)}")
    return names


def _arguments(argv: list[str] | None):
    parser = argparse.ArgumentParser(description="Measure Echo Notes' quality and speed.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--quick", dest="mode", action="store_const", const="quick")
    mode.add_argument("--full", dest="mode", action="store_const", const="full")
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda"], help="default: auto for --quick, cuda for --full"
    )
    parser.add_argument("--model", default="large-v3-turbo")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models", help="speaker models")
    parser.add_argument("--meetings", choices=["all"], help="all four meetings of each AMI series")
    parser.add_argument(
        "--only",
        type=_sections,
        help=f"comma list of {', '.join(SECTIONS)}; speed also runs what it is measured on",
    )
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args(argv)

    args.device = args.device or ("cuda" if args.mode == "full" else "auto")
    args.selected = set(args.only or SECTIONS)
    if "speed" in args.selected:
        args.selected |= {"transcription", "diarization"}
    if args.update_readme:
        if args.mode != "full" or args.selected != set(SECTIONS):
            parser.error("--update-readme needs a --full run of every section")
        try:  # now, not after an hour of measuring
            report.update_readme(README.read_text(encoding="utf-8"), "")
        except ValueError as exc:
            sys.exit(f"error: {exc}")
    return args


def main(argv: list[str] | None = None) -> None:
    args = _arguments(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    speakers = IsolatedSpeakers(args.models_dir)
    if not speakers.available():
        sys.exit(
            "error: speaker models not found. Run python scripts/download_models.py, "
            "or pass the folder that holds them with --models-dir."
        )
    try:
        transcriber = pipeline.load_transcriber(args.device, args.model)
    except RuntimeError as exc:
        sys.exit(f"error: {exc}")
    cfg = pipeline.settings(args.device).model_copy(update={"whisper_model": args.model})

    sizes = SIZES[args.mode]
    if args.meetings:
        sizes = replace(sizes, meetings="abcd")
    results = _describe(args, cfg, transcriber, speakers)
    # A run of only some sections must not overwrite the day's whole one
    stem = results["date"]
    stem += "-partial" if args.selected != set(SECTIONS) else ""
    stem += "-quick" if args.mode == "quick" else ""

    evaluation = Evaluation(sizes, cfg, transcriber, speakers)
    for name in SECTIONS:
        if name in args.selected:
            print(f"== {name}", flush=True)
            results["sections"][name] = getattr(evaluation, name)()
            results["complete"] = set(results["sections"]) == set(SECTIONS)
            _save(results, stem)

    if args.update_readme:
        readme = README.read_text(encoding="utf-8")
        README.write_text(report.update_readme(readme, report.markdown(results)), encoding="utf-8")
    print(f"Results: evals/results/{stem}.md and .json")


if __name__ == "__main__":
    main()
