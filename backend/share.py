from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse

import httpx

CREATE_NO_WINDOW = 0x08000000 if hasattr(subprocess, "CREATE_NO_WINDOW") else 0


class ShareError(Exception):
    pass


def validate_discord_webhook(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme != "https":
        raise ShareError("Webhook URL must use HTTPS")
    if parsed.hostname not in ("discord.com", "discordapp.com"):
        raise ShareError("Webhook host must be discord.com or discordapp.com")
    if not parsed.path.startswith("/api/webhooks/"):
        raise ShareError("Webhook path must start with /api/webhooks/")
    return url


def discord_message(title: str, text: str) -> tuple[str, str | None]:
    """What Discord gets: the message, and the attached file's text when it is too long for one."""
    content = f"**{title}**\n\n{text}"
    if len(content) <= 1900:
        return content, None
    return f"**{title}**", text


def share_discord(
    webhook: str,
    title: str,
    text: str,
    client: httpx.Client | None = None,
) -> None:
    validate_discord_webhook(webhook)
    content, attachment = discord_message(title, text)
    own_client = client is None
    if own_client:
        client = httpx.Client(follow_redirects=False)
    try:
        if attachment is None:
            resp = client.post(
                webhook,
                json={"content": content, "allowed_mentions": {"parse": []}},
            )
        else:
            resp = client.post(
                webhook,
                data={
                    "payload_json": json.dumps(
                        {
                            "content": content,
                            "allowed_mentions": {"parse": []},
                        }
                    )
                },
                files={
                    "files[0]": ("notes.md", attachment.encode("utf-8"), "text/markdown")
                },
            )
        if not resp.is_success:
            raise ShareError(f"Discord webhook returned HTTP {resp.status_code}")
    except httpx.HTTPError as exc:
        # The exception text can contain the webhook address, which is a secret
        raise ShareError(f"Discord request failed ({type(exc).__name__})") from None
    finally:
        if own_client:
            client.close()


def gh_available(run=subprocess.run) -> bool:
    if not shutil.which("gh"):
        return False
    try:
        result = run(
            ["gh", "auth", "status"],
            capture_output=True,
            timeout=10,
            creationflags=CREATE_NO_WINDOW,
        )
        return result.returncode == 0
    except Exception:
        return False


def create_gist(
    filename: str,
    text: str,
    description: str,
    run=subprocess.run,
) -> str:
    try:
        result = run(
            ["gh", "gist", "create", "--filename", filename, "--desc", description, "-"],
            input=text,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=60,
            creationflags=CREATE_NO_WINDOW,
        )
    except Exception as exc:
        raise ShareError(f"Failed to create gist: {exc}") from exc
    if result.returncode != 0:
        raise ShareError(f"gh gist create failed with exit code {result.returncode}")
    url = result.stdout.strip()
    if not url.startswith("https://gist.github.com/"):
        raise ShareError("Unexpected gist URL in output")
    return url


def delete_gist(gist_id: str, run=subprocess.run) -> None:
    if not re.fullmatch(r"[0-9a-fA-F]+", gist_id):
        raise ShareError("Invalid gist ID")
    try:
        result = run(
            ["gh", "gist", "delete", gist_id, "--yes"],
            capture_output=True,
            timeout=30,
            creationflags=CREATE_NO_WINDOW,
        )
    except Exception as exc:
        raise ShareError(f"Failed to delete gist: {exc}") from exc
    if result.returncode != 0:
        raise ShareError(f"gh gist delete failed with exit code {result.returncode}")


def gist_id_from_url(url: str) -> str:
    # The id is the last part: gh may put the user name (which can start with hex letters) first
    match = re.search(r"gist\.github\.com/(?:[^/?#]+/)?([0-9a-fA-F]+)/?(?:[?#]|$)", url)
    if not match:
        raise ShareError("Could not extract gist ID from URL")
    return match.group(1)


class ShareLog:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._entries: list[dict] = []
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    self._entries = data
            except (json.JSONDecodeError, OSError):
                self._entries = []

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.write_text(
            json.dumps(self._entries, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def add(self, url: str, meeting_id: str, title: str) -> dict:
        from datetime import datetime, timezone

        entry = {
            "url": url,
            "gist_id": gist_id_from_url(url),
            "meeting_id": meeting_id,
            "title": title,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        self._entries.append(entry)
        self._save()
        return entry

    def list(self, meeting_id: str | None = None) -> list[dict]:
        if meeting_id is None:
            return list(self._entries)
        return [e for e in self._entries if e.get("meeting_id") == meeting_id]

    def remove(self, gist_id: str) -> bool:
        before = len(self._entries)
        self._entries = [e for e in self._entries if e.get("gist_id") != gist_id]
        if len(self._entries) < before:
            self._save()
            return True
        return False
