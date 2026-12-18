"""Markdown tables from a results file of evals/run.py."""
from __future__ import annotations

START = "<!-- evals:start -->"
END = "<!-- evals:end -->"
_LANGUAGES = {"en": "English", "zh": "Mandarin", "tl": "Tagalog"}
_MEASURES = {"word": "word error rate", "char": "character error rate"}
_DEVICES = {"cuda": "GPU", "cpu": "CPU"}
_DER_HEADERS = ["DER", "DER, lenient"]


def _table(headers: list[str], rows: list[list]) -> str:
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def _percent(rate: float | None) -> str:
    return "n/a" if rate is None else f"{rate * 100:.1f}%"


def _minutes(seconds: float) -> str:
    return f"{seconds / 60:.1f} min"


def _header(results: dict) -> str:
    hardware, versions = results["hardware"], results["versions"]
    revision = versions["whisper_revision"]
    models = ", ".join(f"`{name}` {digest}" for name, digest in versions["speaker_models"].items())
    changed = " with uncommitted changes" if results["app_dirty"] else ""
    return "\n".join(
        [
            f"- Date: {results['date']}",
            f"- Ran on the {_DEVICES.get(results['device'], results['device'])}. "
            f"CPU: {hardware['cpu']}, {hardware['ram_gb']} GB RAM. "
            f"GPU: {hardware['gpu'] or 'none detected'}. OS: {hardware['os']}",
            f"- Whisper `{versions['whisper_model']}`"
            + (f" (revision {revision[:12]})" if revision else "")
            + f", faster-whisper {versions['faster_whisper']}, "
            f"CTranslate2 {versions['ctranslate2']}, sherpa-onnx {versions['sherpa_onnx']}, "
            f"Python {versions['python']}",
            f"- Speaker models (SHA-256 prefix): {models}",
            f"- App commit {results['app_commit'][:7]}{changed}; command: `{results['command']}`",
        ]
    )


def _transcription(section: dict) -> list[str]:
    rows = [
        [
            _LANGUAGES[lang],
            _MEASURES[row["unit"]],
            _percent(row["live"]["rate"]),
            _percent(row["careful"]["rate"]),
            _percent(row["live_as_published"]["rate"]),
            f"{row['clips']} clips in {row['recordings']} recordings, {_minutes(row['audio_seconds'])}",
        ]
        for lang, row in section.items()
    ]
    return [
        "### Transcription errors (FLEURS test split)",
        "Lower is better. The live pass is the rough transcript shown during a meeting; the careful "
        "pass redoes it from the saved audio afterwards. Single sentences are joined into "
        "recordings with silence between them, after each is brought to one speaking level (-26 dBFS). "
        "The last measured column repeats the live pass on the files as published: many are very "
        "quiet, and the live pass only hears audio above a fixed loudness.",
        _table(
            ["Language", "Measure", "Live pass", "Careful pass", "Live pass, as published", "Sample"],
            rows,
        ),
    ]


def _codeswitch(section: list[dict]) -> list[str]:
    rows = [
        [
            " + ".join(_LANGUAGES[lang] for lang in row["pair"].split("+")),
            f"{row['pause_seconds']} s",
            _percent(row["live"]["rate"]),
            _percent(row["careful"]["rate"]),
            f"{row['items']} items, {_minutes(row['audio_seconds'])}",
        ]
        for row in section
    ]
    return [
        "### Code-switching (mixed-token error rate)",
        "Lower is better. Chinese is scored by character and other languages by word. Each item is "
        "two FLEURS clips joined with the given pause, not one person changing language "
        "mid-sentence, so treat it as an approximation of real code-switching.",
        _table(["Languages", "Pause at the switch", "Live pass", "Careful pass", "Sample"], rows),
    ]


def _der_cells(scores: dict) -> list[str]:
    return [_percent(scores["strict"]["der"]), _percent(scores["forgiving"]["der"])]


def _diarization(section: dict) -> list[str]:
    meetings = section["meetings"]
    rows = [
        [
            row["meeting"],
            row["speakers"],
            row["found"],
            *_der_cells(row["app"]),
            row["found_redo"],
            *_der_cells(row["redo"]),
        ]
        for row in meetings
    ]
    overall = section["overall"]
    rows.append(["Overall", "", "", *_der_cells(overall["app"]), "", *_der_cells(overall["redo"])])
    audio = sum(row["audio_seconds"] for row in meetings)
    return [
        "### Speaker separation (diarization error rate, AMI meetings)",
        "Lower is better. DER is missed speech, false alarms and speech given to the wrong person, "
        "over the reference speech time. DER scores every moment, overlaps included; lenient skips "
        "0.25 s on each side of every reference boundary and all overlapped speech. \"Redo "
        "Speakers\" is the app's button that regroups the voices once the number of people is given.",
        _table(
            ["Meeting", "People", "Voices found", *_DER_HEADERS, "Voices after Redo Speakers"]
            + [f"{header} (redo)" for header in _DER_HEADERS],
            rows,
        ),
        f"Sample: {len(meetings)} meetings, {_minutes(audio)} of audio.",
    ]


def _share(tally: dict, outcome: str) -> str:
    count, trials = tally[outcome], tally["trials"]
    return f"{count} ({count / trials:.0%})" if trials else "0"


def _memory(section: dict) -> list[str]:
    outcomes = {
        "Named correctly": "named_right",
        "Named wrongly": "named_wrong",
        "Asked, right name": "asked_right",
        "Asked, wrong name": "asked_wrong",
        "Left unnamed": "unnamed",
        "Not separated": "not_separated",
    }
    rows = [
        [voice, *(_share(section[key], outcome) for outcome in outcomes.values()), section[key]["trials"]]
        for voice, key in (("Remembered", "known"), ("Never heard before", "unknown"))
    ]
    sizes = section["unknown_store_sizes"]
    sample = (
        f"Sample: {section['enrolled']} people remembered from the first meeting of "
        f"{len(section['series'])} series, {section['not_enrolled']} could not be remembered. "
    )
    if max(sizes) == 0:
        sample += (
            "The unknown-voice trials ran against an empty memory, so they show nothing: they "
            "need at least two series."
        )
    else:
        low, high = min(sizes), max(sizes)
        size = str(low) if low == high else f"{low} to {high}"
        sample += f"Each unknown voice was compared with {size} people from the other series."
    return [
        "### Speaker memory (AMI meetings)",
        "\"Asked\" means the app numbered the voice and suggested a name instead of applying it. "
        "For a voice never heard before, leaving it unnamed is the right answer.",
        _table(["Voice", *outcomes, "Trials"], rows),
        sample,
    ]


def _factor(timing: dict | None) -> str:
    return "as above" if timing is None else f"{timing['rtf']:.3f}"


def _speed(section: dict) -> list[str]:
    rows = []
    for run in section["runs"]:
        sample = f"{_minutes(run['live']['audio_seconds'])} transcribed"
        if run["diarization"]:
            sample += f", {_minutes(run['diarization']['audio_seconds'])} diarized"
        rows.append(
            [
                _DEVICES.get(run["device"], run["device"]),
                _factor(run["live"]),
                _factor(run["careful"]),
                _factor(run["diarization"]),
                sample,
            ]
        )
    return [
        "### Speed (real-time factor)",
        "Processing time divided by audio length, with the model already loaded; lower is faster. "
        "Speaker separation runs on the CPU on either device (the sherpa-onnx package has no "
        "CUDA), and the careful pass includes it.",
        _table(["Whisper on", "Live pass", "Careful pass", "Speaker separation alone", "Sample"], rows),
    ]


_SECTIONS = {
    "transcription": _transcription,
    "codeswitch": _codeswitch,
    "diarization": _diarization,
    "memory": _memory,
    "speed": _speed,
}


def markdown(results: dict) -> str:
    """The tables for whatever sections the results hold, with what they were measured on."""
    blocks = []
    if results["mode"] == "quick":
        blocks.append("**QUICK RUN: too small to quote.** It only shows that the evaluation works.")
    if not results["complete"]:
        blocks.append("**INCOMPLETE: not every section has been run.**")
    blocks.append(_header(results))
    for name, render in _SECTIONS.items():
        if name in results["sections"]:
            blocks += render(results["sections"][name])
    return "\n\n".join(blocks) + "\n"


def update_readme(readme: str, table: str) -> str:
    """Replace what is between the two markers, and nothing else."""
    start, end = readme.find(START), readme.find(END)
    if start < 0 or end < start:
        raise ValueError(f"The README needs {START} and then {END}.")
    return f"{readme[: start + len(START)]}\n{table.strip()}\n{readme[end:]}"
