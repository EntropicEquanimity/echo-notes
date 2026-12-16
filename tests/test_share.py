from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
import pytest

from backend.share import (
    ShareError,
    ShareLog,
    create_gist,
    delete_gist,
    share_discord,
    validate_discord_webhook,
)

WEBHOOK = "https://discord.com/api/webhooks/123/abc"


# ── validate_discord_webhook ──────────────────────────────────────────────


def test_validate_webhook_accepts_valid():
    assert validate_discord_webhook(WEBHOOK) == WEBHOOK


def test_validate_webhook_rejects_https_subdomain_trick():
    with pytest.raises(ShareError, match="host"):
        validate_discord_webhook("https://discord.com.evil.com/api/webhooks/x")


def test_validate_webhook_rejects_http_scheme():
    with pytest.raises(ShareError, match="HTTPS"):
        validate_discord_webhook("http://discord.com/api/webhooks/1/abc")


def test_validate_webhook_rejects_bad_path():
    with pytest.raises(ShareError, match="path"):
        validate_discord_webhook("https://discord.com/wrong/123")


# ── share_discord ─────────────────────────────────────────────────────────


def test_share_discord_short_message():
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(204)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    share_discord(WEBHOOK, "Title", "Short body", client=client)
    client.close()

    body = json.loads(captured[0].content)
    assert body["content"] == "**Title**\n\nShort body"
    assert body["allowed_mentions"] == {"parse": []}


def test_share_discord_long_message_uses_multipart():
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(204)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    share_discord(WEBHOOK, "T", "x" * 2000, client=client)
    client.close()

    assert "multipart/form-data" in captured[0].headers["content-type"]
    assert b"notes.md" in captured[0].content


def test_share_discord_error_does_not_leak_webhook_url():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, text="rate limited")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(ShareError) as exc_info:
        share_discord(WEBHOOK, "T", "body", client=client)
    client.close()

    assert "429" in str(exc_info.value)
    assert WEBHOOK not in str(exc_info.value)


# ── create_gist ───────────────────────────────────────────────────────────


def test_create_gist_passes_text_and_no_public():
    calls: list[dict] = []

    class FakeResult:
        returncode = 0
        stdout = "https://gist.github.com/abc123\n"

    def fake_run(cmd, **kwargs):
        calls.append({"cmd": cmd, "kwargs": kwargs})
        return FakeResult()

    url = create_gist("test.md", "hello world", "desc", run=fake_run)
    assert url == "https://gist.github.com/abc123"
    assert calls[0]["kwargs"]["input"] == "hello world"
    assert "--public" not in calls[0]["cmd"]


# ── delete_gist ───────────────────────────────────────────────────────────


def test_delete_gist_rejects_non_hex():
    with pytest.raises(ShareError, match="Invalid gist ID"):
        delete_gist("not-hex!")


# ── ShareLog ──────────────────────────────────────────────────────────────


def test_share_log_add_list_remove(tmp_path: Path):
    log_path = tmp_path / "log.json"
    log = ShareLog(log_path)

    entry = log.add("https://gist.github.com/aabb01", "mtg1", "Notes")
    assert entry["gist_id"] == "aabb01"
    assert entry["meeting_id"] == "mtg1"

    # persisted
    log2 = ShareLog(log_path)
    assert len(log2.list()) == 1
    assert log2.list("mtg1")[0]["title"] == "Notes"
    assert log2.list("other") == []

    assert log2.remove("aabb01") is True
    assert log2.remove("aabb01") is False
    assert log2.list() == []
