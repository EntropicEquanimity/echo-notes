"""Export, share and translate endpoints. No network, no gh, no real settings or notes."""
from __future__ import annotations

import importlib
import json
import logging
from urllib.parse import parse_qs, unquote

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import config, share, translate
from backend.storage import MeetingRecord, Sidecar, TranscriptSegment
from tests.test_redo import FakeSpeakers, FakeTranscriber

BASE = "http://127.0.0.1:8765"
WEBHOOK = "https://discord.com/api/webhooks/123/made-up-token"
GIST_URL = "https://gist.github.com/Example-User/0123abcdef"


class Outside:
    """Stands in for Discord, Google and gh, and records what reached them."""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []
        self.commands: list[tuple[list[str], dict]] = []
        self.signed_in = True
        self.fail_after = None  # Google starts failing after this many requests
        self.on_translate = None

    def http(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        host = request.url.host
        if host == "discord.com":
            return httpx.Response(204)
        assert host in ("translate.googleapis.com", "translation.googleapis.com")
        if self.on_translate:
            self.on_translate()
        if self.fail_after is not None and len(self.requests) > self.fail_after:
            return httpx.Response(429)
        if host == "translation.googleapis.com":
            lines = json.loads(request.content)["q"]
            done = [{"translatedText": f"T:{line}"} for line in lines]
            return httpx.Response(200, json={"data": {"translations": done}})
        lines = parse_qs(request.content.decode())["q"][0].split("\n")
        return httpx.Response(200, json=[[["\n".join(f"T:{line}" for line in lines), ""]]])

    def gh(self, command, **kwargs):
        self.commands.append((command, kwargs))

        class Result:
            returncode = 0 if self.signed_in else 1
            stdout = GIST_URL + "\n" if command[1:3] == ["gist", "create"] else ""

        return Result()


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(config, "DEFAULT_NOTES_DIR", tmp_path / "notes")
    main = importlib.import_module("backend.main")
    state = main.AppState(transcriber=FakeTranscriber(), speakers=FakeSpeakers())
    outside = Outside()
    state.http_client = httpx.Client(transport=httpx.MockTransport(outside.http))
    state.gh_run = outside.gh
    monkeypatch.setattr(share.shutil, "which", lambda name: "gh")
    monkeypatch.setattr(main, "state", state)
    client = TestClient(main.app, base_url=BASE)
    client.state = state
    client.outside = outside
    yield client
    state.llm_server.stop()


def _meeting(api, lines=("hello there", "see you"), title="週會 Ana's \"plan\"", notes="## 摘要\n- 中文 ñ"):
    return api.state.storage.save(
        MeetingRecord(
            id="m1",
            title=title,
            created_at="2026-01-01T09:00:00",
            notes=notes,
            transcript=[
                TranscriptSegment(timestamp=i * 5, source="system", speaker="Ana", text=t, lang="en")
                for i, t in enumerate(lines)
            ],
        )
    )


def _sidecar(api) -> Sidecar:
    return Sidecar(api.state.storage.notes_dir, "m1")


def _translate(api, target="ja"):
    return api.post("/api/meetings/m1/translate", json={"target": target})


# --- downloads ---


def test_chinese_title_download_header(api):
    _meeting(api, title="週會 記錄 v2")
    res = api.get("/api/meetings/m1/export", params={"content": "both", "fmt": "txt"})
    assert res.status_code == 200
    header = res.headers["content-disposition"]
    assert header.startswith('attachment; filename="v2.txt"; filename*=UTF-8\'\'')
    assert unquote(header.split("filename*=UTF-8''")[1]) == "週會 記錄 v2.txt"
    assert "中文 ñ" in res.content.decode("utf-8-sig")


@pytest.mark.parametrize("fmt", ["txt", "md", "docx", "pdf", "srt"])
def test_every_format_downloads(api, fmt):
    _meeting(api)
    res = api.get("/api/meetings/m1/export", params={"content": "transcript", "fmt": fmt})
    assert res.status_code == 200 and res.content


@pytest.mark.parametrize(
    "params",
    [
        {"content": "notes", "fmt": "srt"},
        {"content": "transcript", "fmt": "exe"},
        {"content": "transcript", "fmt": "txt", "mode": "both", "lang": "ja"},
    ],
)
def test_impossible_download_says_why(api, params):
    _meeting(api)
    res = api.get("/api/meetings/m1/export", params=params)
    assert res.status_code == 400 and res.json()["detail"]


def test_nothing_to_download(api):
    _meeting(api, notes="")
    assert api.get("/api/meetings/m1/export", params={"content": "notes"}).status_code == 400
    assert api.get("/api/meetings/nope/export").status_code == 404


# --- translation ---


def test_translation_is_stored_beside_the_transcript(api):
    _meeting(api)
    _sidecar(api).save({"redo": {"state": "done"}, "voices": {"Ana": [1.0]}})

    res = _translate(api)

    assert res.status_code == 200
    meeting = res.json()
    ids = [s["id"] for s in meeting["transcript"]]
    assert meeting["translations"]["ja"] == {ids[0]: "T:hello there", ids[1]: "T:see you"}
    assert [s["text"] for s in meeting["transcript"]] == ["hello there", "see you"]
    data = _sidecar(api).load()
    assert data["translations"]["ja"][translate.text_key("see you")] == "T:see you"
    assert data["redo"] == {"state": "done"} and data["voices"] == {"Ana": [1.0]}

    res = api.get(
        "/api/meetings/m1/export",
        params={"content": "transcript", "fmt": "txt", "mode": "both", "lang": "ja"},
    )
    text = res.content.decode("utf-8-sig")
    assert "hello there" in text and "T:hello there" in text


def test_translated_lines_are_not_sent_again(api):
    _meeting(api)
    _translate(api)
    sent = len(api.outside.requests)
    assert _translate(api).status_code == 200
    assert len(api.outside.requests) == sent


def test_failure_keeps_finished_lines(api):
    meeting = _meeting(api)
    meeting.transcript[1].lang = "fr"  # a second request, which fails
    api.state.storage.save(meeting)
    api.outside.fail_after = 1

    res = _translate(api)

    assert res.status_code == 502
    assert "1 of 2" in res.json()["detail"]
    assert list(_sidecar(api).load()["translations"]["ja"].values()) == ["T:hello there"]

    api.outside.fail_after = None
    api.outside.requests.clear()
    assert _translate(api).status_code == 200
    sent = [parse_qs(r.content.decode())["q"][0] for r in api.outside.requests]
    assert sent == ["see you"]


def test_keys_written_while_translating_survive(api):
    _meeting(api)
    api.outside.on_translate = lambda: _sidecar(api).save({"redo": {"state": "done"}})
    assert _translate(api).status_code == 200
    assert _sidecar(api).load()["redo"] == {"state": "done"}


def test_translating_a_deleted_meeting_writes_nothing(api):
    _meeting(api)
    api.outside.on_translate = lambda: api.state.storage.delete("m1")
    assert _translate(api).status_code == 404
    assert not _sidecar(api).path.exists()


def test_api_key_from_settings_uses_the_official_route(api):
    _meeting(api)
    api.state.settings.google_api_key = " made-up-key "
    assert _translate(api).status_code == 200
    request = api.outside.requests[0]
    assert request.url.host == "translation.googleapis.com"
    assert request.headers["x-goog-api-key"] == "made-up-key"
    assert "made-up-key" not in str(request.url)


def test_unknown_language_sends_nothing(api):
    _meeting(api)
    assert _translate(api, "xx").status_code == 400
    assert api.outside.requests == []


# --- sharing ---


def _preview(api, **params):
    return api.get("/api/meetings/m1/share/preview", params=params).json()


def test_discord_sends_what_the_preview_showed(api, caplog):
    _meeting(api)
    api.state.settings.discord_webhook = WEBHOOK
    preview = _preview(api)
    assert api.outside.requests == []  # a preview sends nothing

    with caplog.at_level(logging.INFO):
        res = api.post("/api/meetings/m1/share/discord", json={"digest": preview["digest"]})

    assert res.status_code == 200
    body = json.loads(api.outside.requests[0].content)
    assert body["content"] == preview["discord"]["message"]
    assert body["allowed_mentions"] == {"parse": []}
    assert "中文" in body["content"] and "hello there" not in body["content"]  # notes by default
    assert "made-up-token" not in caplog.text


def test_long_discord_preview_shows_the_attachment(api):
    _meeting(api, notes="word " * 800)
    preview = _preview(api)
    assert preview["discord"]["message"] == f"**{preview['title']}**"
    assert "word word" in preview["discord"]["attachment"]


def test_changed_meeting_needs_a_new_preview(api):
    meeting = _meeting(api)
    api.state.settings.discord_webhook = WEBHOOK
    digest = _preview(api)["digest"]
    meeting.notes = "something else"
    api.state.storage.save(meeting)

    for service in ("discord", "gist"):
        res = api.post(f"/api/meetings/m1/share/{service}", json={"digest": digest})
        assert res.status_code == 409
    assert api.outside.requests == []
    assert not any(c[1:3] == ["gist", "create"] for c, _ in api.outside.commands)


@pytest.mark.parametrize("webhook", ["", "https://evil.example/api/webhooks/1/x"])
def test_discord_needs_a_discord_webhook(api, webhook):
    _meeting(api)
    api.state.settings.discord_webhook = webhook
    status = api.get("/api/meetings/m1/share/gist").json()["discord"]
    assert not status["available"] and status["reason"]
    res = api.post("/api/meetings/m1/share/discord", json={"digest": _preview(api)["digest"]})
    assert res.status_code == 400
    assert api.outside.requests == []


def test_gist_link_is_made_listed_and_deleted(api):
    _meeting(api)
    preview = _preview(api, content="both")

    res = api.post(
        "/api/meetings/m1/share/gist", json={"content": "both", "digest": preview["digest"]}
    )

    assert res.status_code == 200
    assert res.json()["url"] == GIST_URL and res.json()["gist_id"] == "0123abcdef"
    command, kwargs = next(c for c in api.outside.commands if c[0][1:3] == ["gist", "create"])
    assert "--public" not in command
    assert kwargs["input"] == preview["markdown"]
    assert not any("hello there" in part for part in command)
    log = api.state.storage.notes_dir / ".echo" / "shares.json"
    assert json.loads(log.read_text(encoding="utf-8"))[0]["url"] == GIST_URL
    listed = api.get("/api/meetings/m1/share/gist").json()
    assert [e["url"] for e in listed["links"]] == [GIST_URL]
    assert listed["github"] == {"available": True, "reason": ""}

    assert api.delete("/api/shares/0123abcdef").status_code == 200
    assert api.outside.commands[-1][0] == ["gh", "gist", "delete", "0123abcdef", "--yes"]
    assert api.get("/api/meetings/m1/share/gist").json()["links"] == []


def test_only_gists_made_here_can_be_deleted(api):
    assert api.delete("/api/shares/fedcba").status_code == 404
    assert api.outside.commands == []


def test_github_unavailable_without_signed_in_gh(api, monkeypatch):
    _meeting(api)
    api.outside.signed_in = False
    status = api.get("/api/meetings/m1/share/gist").json()["github"]
    assert not status["available"] and "signed in" in status["reason"]
    res = api.post("/api/meetings/m1/share/gist", json={"digest": _preview(api)["digest"]})
    assert res.status_code == 503

    monkeypatch.setattr(share.shutil, "which", lambda name: None)
    status = api.get("/api/meetings/m1/share/gist").json()["github"]
    assert "not installed" in status["reason"]


@pytest.mark.parametrize(
    "url",
    ["https://gist.github.com/0123abcdef", GIST_URL, "https://gist.github.com/Ed/0123abcdef"],
)
def test_gist_id_is_the_last_part(url):
    assert share.gist_id_from_url(url) == "0123abcdef"


def test_secrets_are_kept_in_settings(api):
    settings = api.get("/api/settings").json()
    assert settings["google_api_key"] == "" and settings["discord_webhook"] == ""
    settings.update(google_api_key="made-up-key", discord_webhook=WEBHOOK)
    assert api.put("/api/settings", json=settings).status_code == 200
    assert api.get("/api/settings").json()["discord_webhook"] == WEBHOOK
