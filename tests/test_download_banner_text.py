"""The first-launch download error banner text (frontend/app.js downloadErrorText), run in Node."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

APP_JS = Path(__file__).resolve().parent.parent / "frontend" / "app.js"
NODE = shutil.which("node")


def error_text(reason):
    source = APP_JS.read_text(encoding="utf-8")
    match = re.search(r"^function downloadErrorText\(.*?^\}$", source, re.S | re.M)
    assert match, "downloadErrorText not found in app.js"
    script = f"{match.group(0)}\nprocess.stdout.write(JSON.stringify(downloadErrorText({json.dumps(reason)})));"
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, encoding="utf-8", check=True)
    return json.loads(out.stdout)


pytestmark = pytest.mark.skipif(NODE is None, reason="node is not installed")


def test_reason_is_shown_with_both_hints():
    assert error_text("[Errno 28] No space left on device") == (
        "Could not download the speech model: [Errno 28] No space left on device. "
        "Check your internet connection and free disk space, then try again."
    )


def test_long_reason_is_cut_to_its_first_line_and_a_sensible_length():
    text = error_text("x" * 500 + "\nTraceback line two")
    reason = text.removeprefix("Could not download the speech model: ").split(". Check")[0]
    assert len(reason) <= 120
    assert reason.endswith("\u2026")
    assert "Traceback" not in text


def test_missing_reason_still_reads_well():
    assert error_text(None) == (
        "Could not download the speech model: unknown error. "
        "Check your internet connection and free disk space, then try again."
    )


def test_reason_ending_in_a_full_stop_gets_no_double_stop():
    assert error_text("Connection refused.").startswith(
        "Could not download the speech model: Connection refused. Check"
    )
