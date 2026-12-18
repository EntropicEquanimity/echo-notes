from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "installer" / "check_staging.py"


def load_script():
    spec = importlib.util.spec_from_file_location("check_staging_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clean_tree(root: Path) -> Path:
    app = root / "app"
    (app / "backend").mkdir(parents=True)
    (app / "backend" / "main.py").write_text("print('hello')\n", encoding="utf-8")
    (app / "README.md").write_text("# Echo Notes\n", encoding="utf-8")
    return root


@pytest.mark.parametrize(
    "relative, is_dir",
    [
        ("config.json", False),
        ("speakers.json", False),
        ("a.wav", False),
        ("echo_notes.log", False),
        (".env", False),
        (".venv", True),
    ],
)
def test_scan_flags_each_forbidden_name(tmp_path, relative, is_dir):
    cs = load_script()
    root = clean_tree(tmp_path)
    target = root / "app" / relative
    if is_dir:
        target.mkdir()
        (target / "pyvenv.cfg").write_text("home = x\n", encoding="utf-8")
    else:
        target.write_bytes(b"x")
    problems = cs.scan(root)
    assert problems, f"{relative} was not flagged"
    assert any(relative in p for p in problems)


def test_scan_flags_webhook_and_personal_text(tmp_path):
    cs = load_script()
    root = clean_tree(tmp_path)
    (root / "app" / "hook.py").write_text(
        'URL = "https://discord.com/api/webhooks/1/x"\n', encoding="utf-8"
    )
    (root / "app" / "path.py").write_text('P = r"C:\\Users\\someone"\n', encoding="utf-8")
    problems = cs.scan(root)
    assert any("hook.py" in p and "discord.com/api/webhooks" in p for p in problems)
    assert any("path.py" in p and "C:\\Users\\" in p for p in problems)


def test_scan_ignores_binary_and_clean_tree(tmp_path):
    cs = load_script()
    root = clean_tree(tmp_path)
    assert cs.scan(root) == []
    (root / "app" / "model.onnx").write_bytes(b"\x00\x01joshu\x00\xff")
    assert cs.scan(root) == []


def test_cli_exit_code(tmp_path):
    root = clean_tree(tmp_path)
    clean = subprocess.run([sys.executable, str(SCRIPT), str(root)], capture_output=True, text=True)
    assert clean.returncode == 0, clean.stdout + clean.stderr
    (root / "app" / "config.json").write_text("{}", encoding="utf-8")
    dirty = subprocess.run([sys.executable, str(SCRIPT), str(root)], capture_output=True, text=True)
    assert dirty.returncode == 1
    assert "config.json" in dirty.stdout


def test_scan_checks_common_words_and_emails_in_app_only(tmp_path):
    cs = load_script()
    root = clean_tree(tmp_path)
    package = root / "runtime" / "Lib" / "site-packages" / "pkg"
    package.mkdir(parents=True)
    (package / "stats.py").write_text(
        "# entropy of a distribution; author Joshua <someone@gmail.com>\n", encoding="utf-8"
    )
    assert cs.scan(root) == []
    (root / "app" / "notes.py").write_text("# entropy\n", encoding="utf-8")
    assert any("app/notes.py" in p for p in cs.scan(root))


def test_scan_flags_user_paths_in_runtime_except_allowed_text(tmp_path, monkeypatch):
    cs = load_script()
    root = clean_tree(tmp_path)
    package = root / "runtime" / "Lib" / "site-packages" / "pkg"
    package.mkdir(parents=True)
    built = package / "config.py"
    built.write_text('PATH = r"C:\\Users\\runneradmin\\tmp"\n', encoding="utf-8")
    assert any("pkg/config.py" in p for p in cs.scan(root))
    monkeypatch.setitem(
        cs.ALLOWED_TEXT,
        "runtime/Lib/site-packages/pkg/config.py",
        ("C:\\Users\\runneradmin\\", "build machine path"),
    )
    assert cs.scan(root) == []
    built.write_text('A = r"C:\\Users\\runneradmin\\x"\nB = r"C:\\Users\\someone"\n', encoding="utf-8")
    assert any("pkg/config.py" in p for p in cs.scan(root))
