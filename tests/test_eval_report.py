"""The Markdown tables and the README block made from a results file."""
from __future__ import annotations

import pytest

from evals import report

GPU = "NVIDIA GeForce Made-Up 4090 (24564 MiB, driver 600.0)"


def _rate(rate):
    return {"rate": rate, "errors": 1, "substitutions": 1, "deletions": 0, "insertions": 0, "ref_units": 10}


def _der(value):
    return {"der": value, "missed": 1.0, "false_alarm": 1.0, "confusion": 1.0, "total": 100.0}


def _scores(strict, forgiving):
    return {"strict": _der(strict), "forgiving": _der(forgiving)}


def _tally(**counts):
    names = ("not_separated", "asked_right", "asked_wrong", "unnamed", "named_right", "named_wrong")
    filled = {name: counts.get(name, 0) for name in names}
    return {**filled, "trials": sum(filled.values())}


def _speed(rtf, audio_seconds=600.0):
    return {"seconds": rtf * audio_seconds, "audio_seconds": audio_seconds, "rtf": rtf}


def _results(mode="full", complete=True):
    return {
        "date": "2026-12-18",
        "mode": mode,
        "complete": complete,
        "command": f"python evals/run.py --{mode}",
        "app_commit": "0123456789abcdef",
        "app_dirty": False,
        "device": "cuda",
        "hardware": {"os": "Windows 10", "cpu": "Made-up CPU", "ram_gb": 32, "gpu": GPU},
        "versions": {
            "python": "3.14.2",
            "faster_whisper": "1.2.1",
            "ctranslate2": "4.9.1",
            "sherpa_onnx": "2.0.4",
            "whisper_model": "large-v3-turbo",
            "whisper_revision": "abcdef0123456789",
            "speaker_models": {"model.onnx": "aaaabbbbcccc"},
        },
        "settings": {"languages": ["en", "tl", "zh"], "chinese_script": "traditional"},
        "sections": {
            "transcription": {
                "en": {
                    "unit": "word",
                    "clips": 100,
                    "recordings": 5,
                    "audio_seconds": 972.0,
                    "live": _rate(0.123),
                    "careful": _rate(0.081),
                    "live_as_published": _rate(0.6),
                }
            },
            "codeswitch": [
                {
                    "pair": "en+zh",
                    "pause_seconds": 0.3,
                    "items": 20,
                    "audio_seconds": 312.0,
                    "live": _rate(0.4),
                    "careful": _rate(0.25),
                    "live_as_published": _rate(0.7),
                }
            ],
            "diarization": {
                "meetings": [
                    {
                        "meeting": "ES2004a",
                        "audio_seconds": 1049.0,
                        "speakers": 4,
                        "found": 9,
                        "found_redo": 4,
                        "app": _scores(0.31, 0.21),
                        "redo": _scores(0.27, 0.17),
                    }
                ],
                "overall": {"app": _scores(0.32, 0.22), "redo": _scores(0.28, 0.18)},
            },
            "memory": {
                "known": _tally(named_right=10, asked_right=1, unnamed=1),
                "unknown": _tally(unnamed=11, named_wrong=1),
                "enrolled": 12,
                "not_enrolled": 0,
                "series": ["ES2004", "IS1009"],
                "unknown_store_sizes": [9, 12],
            },
            "speed": {
                "runs": [
                    {
                        "device": "cuda",
                        "live": _speed(0.05),
                        "careful": _speed(0.12),
                        "diarization": _speed(0.08, 500.0),
                    },
                    {"device": "cpu", "live": _speed(0.9), "careful": _speed(1.4), "diarization": None},
                ]
            },
        },
    }


def test_a_full_report_says_what_was_measured_and_on_what():
    text = report.markdown(_results())

    for expected in (
        "2026-12-18",
        GPU,
        "large-v3-turbo",
        "100 clips",
        "Live pass",
        "Careful pass",
        "12.3%",
        "8.1%",
        "English + Mandarin",
        "ES2004a",
        "31.0%",
        "20 items",
        "10 (83%)",
        "0.050",
        "1.400",
    ):
        assert expected in text
    assert "QUICK RUN" not in text
    assert "INCOMPLETE" not in text


def test_a_quick_run_is_marked_as_too_small():
    assert "QUICK RUN: too small to quote" in report.markdown(_results(mode="quick"))


def test_an_unfinished_run_is_marked_and_shows_only_what_it_has():
    results = _results(complete=False)
    results["sections"] = {"transcription": results["sections"]["transcription"]}

    text = report.markdown(results)

    assert "INCOMPLETE" in text
    assert "100 clips" in text
    assert text.count("\n| ---") == 1
    assert "Speaker memory" not in text


def test_an_empty_memory_is_not_passed_off_as_a_result():
    results = _results()
    results["sections"]["memory"]["unknown_store_sizes"] = [0]

    assert "empty memory" in report.markdown(results)


def test_the_readme_changes_only_between_the_markers():
    readme = "# App\n<!-- evals:start -->\nPENDING\n<!-- evals:end -->\nAfter\n"

    updated = report.update_readme(readme, "| a |\n")

    assert updated == "# App\n<!-- evals:start -->\n| a |\n<!-- evals:end -->\nAfter\n"


@pytest.mark.parametrize(
    "readme",
    ["no markers", "<!-- evals:start --> only", "<!-- evals:end --> first <!-- evals:start -->"],
)
def test_a_readme_without_the_markers_is_refused(readme):
    with pytest.raises(ValueError):
        report.update_readme(readme, "| a |")
