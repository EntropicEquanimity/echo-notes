"""Scan an installer staging folder for files and text that must never ship.

Usage: python installer/check_staging.py <staging dir>   (exit 1 and list problems when any)

The staging folder holds `app\\` (the repo's tracked files) and `runtime\\` (the embeddable
Python plus third-party packages from PyPI). The forbidden file and folder names apply to both.
Text rules apply to both unless marked `app_only`. Third-party packages are full of author
credits ("Joshua ...", "...@gmail.com") and ordinary words ("entropy" in numpy), so those rules
are checked in `app\\` only. In `runtime\\` the text that would betray a leak from the build
machine is still checked everywhere: a user-profile path (which also covers the owner's user
name in a path) and a webhook address. A known, harmless hit in third-party code goes in
ALLOWED_TEXT: one exact file and the exact text to ignore there, with the reason; any other
occurrence in that file is still reported.
"""
from __future__ import annotations

import sys
from fnmatch import fnmatch
from pathlib import Path
from typing import NamedTuple

FORBIDDEN_FILES = ("config.json", "speakers.json", "*.wav", "*.log", ".env")
FORBIDDEN_DIRS = (".venv", ".git", ".worktrees", "evals/data")


class TextRule(NamedTuple):
    pattern: str  # matched case-insensitively
    app_only: bool = False


# Extend this list to forbid more text. Matching ignores case.
TEXT_RULES = (
    TextRule("discord.com/api/webhooks"),
    TextRule("joshu", app_only=True),
    TextRule("entropy", app_only=True),
    TextRule("@gmail.com", app_only=True),
    TextRule("C:\\Users\\"),
)

# Path relative to the staging root (forward slashes) -> (exact text to ignore there, why).
ALLOWED_TEXT: dict[str, tuple[str, str]] = {
    "runtime/Lib/site-packages/numpy/__config__.py": (
        "C:\\Users\\runneradmin\\",
        "numpy's record of its own build: the GitHub Actions runner's temp folder",
    ),
    "runtime/Lib/site-packages/click/utils.py": (
        "C:\\Users\\<user>\\",
        "docstring example of where Windows keeps app data",
    ),
}

BINARY_SNIFF = 8192


def _is_binary(path: Path) -> bool:
    with path.open("rb") as handle:
        return b"\x00" in handle.read(BINARY_SNIFF)


def _dir_problem(rel: Path) -> str | None:
    parts = rel.parts
    for forbidden in FORBIDDEN_DIRS:
        want = tuple(forbidden.split("/"))
        if parts[-len(want):] == want:
            return f"forbidden folder: {rel.as_posix()}"
    return None


def scan(root: Path) -> list[str]:
    """Return one human-readable problem per finding under root (empty when clean)."""
    root = Path(root)
    problems: list[str] = []
    rules = [(rule, rule.pattern.lower().encode("utf-8")) for rule in TEXT_RULES]
    stack = [root]
    while stack:
        folder = stack.pop()
        for entry in sorted(folder.iterdir()):
            rel = entry.relative_to(root)
            if entry.is_dir() and not entry.is_symlink():
                problem = _dir_problem(rel)
                if problem:
                    problems.append(problem)  # do not descend: one finding per folder
                else:
                    stack.append(entry)
                continue
            if not entry.is_file():
                continue
            if any(fnmatch(entry.name.lower(), name) for name in FORBIDDEN_FILES):
                problems.append(f"forbidden file: {rel.as_posix()}")
                continue
            if _is_binary(entry):
                continue
            # Strict everywhere except under runtime\ (so scanning app\ alone stays strict)
            in_runtime = len(rel.parts) > 1 and rel.parts[0] == "runtime"
            data = entry.read_bytes().lower()
            allowed = ALLOWED_TEXT.get(rel.as_posix())
            if allowed:
                data = data.replace(allowed[0].lower().encode("utf-8"), b"")
            for rule, needle in rules:
                if rule.app_only and in_runtime:
                    continue
                if needle in data:
                    problems.append(f"forbidden text '{rule.pattern}' in {rel.as_posix()}")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print(__doc__)
        return 2
    root = Path(argv[0])
    if not root.is_dir():
        print(f"not a folder: {root}")
        return 2
    problems = scan(root)
    for problem in problems:
        print(problem)
    if problems:
        print(f"{len(problems)} problem(s) found")
        return 1
    print("staging is clean")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
