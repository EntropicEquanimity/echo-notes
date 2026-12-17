"""Request safety, engine endpoints and closing. No startup work runs and nothing exits."""
from __future__ import annotations

import asyncio
import importlib
import json
import time
from threading import Thread

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend import config, llm
from backend.config import AppSettings
from backend.diarize_process import IsolatedSpeakers
from backend.lifecycle import IdleShutdown
from backend.redo import run_redo
from backend.speakers import Interrupted, VoiceStore
from backend.storage import MarkdownStorage, MeetingRecord, Sidecar, TranscriptSegment
from tests.test_redo import FakeSpeakers, FakeTranscriber, _meeting, _state, _write_audio
from tests.test_summarizer import FakeEngine

BASE = "http://127.0.0.1:8765"
WS = "ws://127.0.0.1:8765/ws/live"


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(config, "DEFAULT_NOTES_DIR", tmp_path / "notes")
    main = importlib.import_module("backend.main")
    state = main.AppState(transcriber=FakeTranscriber(), speakers=FakeSpeakers())
    monkeypatch.setattr(main, "state", state)
    monkeypatch.setattr(main, "_exit_soon", lambda: None)
    client = TestClient(main.app, base_url=BASE)
    client.state = state
    client.main = main
    yield client
    state.llm_server.stop()


# --- request safety ---


def test_own_window_is_accepted(api):
    assert api.get("/api/settings").status_code == 200
    assert api.get("/api/settings", headers={"Origin": BASE}).status_code == 200
    local = {"Host": "localhost:8765", "Origin": "http://localhost:8765"}
    assert api.get("/api/settings", headers=local).status_code == 200
    with api.websocket_connect(WS, headers={"Origin": BASE}) as ws:
        assert ws.receive_json()["type"] == "init"


@pytest.mark.parametrize(
    "origin",
    ["https://evil.example", "http://127.0.0.1:9999", "https://127.0.0.1:8765", "null", ""],
)
def test_foreign_origin_rejected(api, origin):
    _meeting(api.state.storage)

    response = api.delete("/api/meetings/m1", headers={"Origin": origin})

    assert response.status_code == 403
    assert api.state.storage.get("m1") is not None
    assert "access-control-allow-origin" not in response.headers


@pytest.mark.parametrize("host", ["evil.example:8765", "127.0.0.1:9999", "127.0.0.1", "[::1]:8765"])
def test_foreign_host_rejected(api, host):
    for path in ("/api/settings", "/", "/static/app.js"):
        assert api.get(path, headers={"Host": host}).status_code == 403


@pytest.mark.parametrize(
    "headers", [{"Origin": "https://evil.example"}, {"Host": "evil.example:8765"}]
)
def test_websocket_origin_rejected(api, headers):
    with pytest.raises(WebSocketDisconnect):
        with api.websocket_connect(WS, headers=headers) as ws:
            ws.receive_json()
    assert not api.state.ws_clients


def test_page_is_never_served_from_a_stale_cache(api):
    response = api.get("/")

    assert response.headers["cache-control"] == "no-store"
    for name in ("styles.css", "speakers.js", "share.js", "app.js"):
        assert f"/static/{name}?v=" in response.text
        assert f'/static/{name}"' not in response.text


def test_no_cors_headers(api):
    response = api.options(
        "/api/settings",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "PUT"},
    )

    assert response.status_code == 403
    assert not any(h.startswith("access-control") for h in response.headers)


# --- engines ---


def _install(monkeypatch, *installed):
    """Pretend exactly these tools are installed."""
    for cls in (llm.CliEngine, llm.CursorEngine):
        monkeypatch.setattr(cls, "executable", lambda self: ["x"] if self.id in installed else None)


def test_engines_lists_only_installed_tools(api, monkeypatch):
    _install(monkeypatch, "grok")

    data = api.get("/api/engines").json()

    assert data["selected"] == "local"
    assert [e["id"] for e in data["engines"]] == ["local", "grok"]
    assert data["engines"][1]["company"] == "xAI"


def test_summary_uses_the_chosen_engine(api, monkeypatch):
    _meeting(api.state.storage)
    engine = FakeEngine("made-up notes")
    monkeypatch.setattr(api.state, "engine", lambda: engine)

    response = api.post("/api/meetings/m1/summarize", json={})
    answer = api.post("/api/meetings/m1/ask", json={"question": "what happened?"})

    assert '"type": "done"' in response.text
    assert '"token": "made-up notes"' in answer.text
    record = api.state.storage.get("m1")
    assert (record.notes, record.model) == ("made-up notes", "fake")


@pytest.mark.parametrize("chosen", ["claude", "made-up-engine"])
def test_unusable_engine_never_falls_back(api, monkeypatch, chosen):
    _meeting(api.state.storage)
    _install(monkeypatch)
    monkeypatch.setattr(llm.LocalEngine, "stream", lambda *a: pytest.fail("fell back to local"))
    api.state.settings.ai_engine = chosen

    for path, body in (("summarize", {}), ("ask", {"question": "hi"})):
        assert api.post(f"/api/meetings/m1/{path}", json=body).status_code == 503


def test_old_ollama_settings_are_dropped(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    monkeypatch.setattr(config, "CONFIG_PATH", path)
    old = {
        "config_version": 2,
        "notes_dir": str(tmp_path / "notes"),
        "whisper_model": "small",
        "ollama_url": "http://127.0.0.1:11434",
        "ollama_model": "made-up",
    }
    path.write_text(json.dumps(old), encoding="utf-8")

    settings = config.load_settings()

    assert settings.whisper_model == "small"
    assert (settings.ai_engine, settings.llm_url, settings.llm_model, settings.llm_server_command) == (
        "local",
        "http://127.0.0.1:8080/v1",
        "qwen4-35b-a3b",
        "",
    )
    assert not [k for k in json.loads(path.read_text(encoding="utf-8")) if k.startswith("ollama")]


def test_changing_the_server_replaces_only_on_a_real_change(api):
    first = api.state.llm_server
    settings = api.get("/api/settings").json()

    api.put("/api/settings", json={**settings, "vad_threshold": 0.01})
    assert api.state.llm_server is first

    api.put("/api/settings", json={**settings, "llm_url": "http://127.0.0.1:1/v1"})
    assert api.state.llm_server is not first
    assert api.state.llm_server.url == "http://127.0.0.1:1/v1"


# --- closing ---


class Clock:
    now = 100.0

    def __call__(self):
        return self.now


def test_idle_shutdown_needs_a_prior_client():
    clock = Clock()
    idle = IdleShutdown(clock=clock)

    for clock.now in (100, 200, 1000):
        assert not idle.should_exit(clients=0, recording=False)

    assert not idle.should_exit(clients=1, recording=False)
    clock.now = 2000
    assert not idle.should_exit(clients=0, recording=False)
    clock.now = 2009.9
    assert not idle.should_exit(clients=0, recording=False)
    clock.now = 2010
    assert idle.should_exit(clients=0, recording=False)


def test_reload_restarts_the_grace_period():
    clock = Clock()
    idle = IdleShutdown(clock=clock)
    idle.should_exit(1, False)

    idle.should_exit(0, False)
    clock.now += 9
    idle.should_exit(1, False)
    clock.now += 9

    assert not idle.should_exit(0, False)


def test_recording_gets_a_longer_grace_period():
    clock = Clock()
    idle = IdleShutdown(clock=clock)
    idle.should_exit(1, True)
    idle.should_exit(0, True)

    clock.now += 29
    assert not idle.should_exit(0, True)
    clock.now += 1
    assert idle.should_exit(0, True)


def test_shutdown_saves_the_recording_and_stops_everything(api, monkeypatch):
    stopped: list = []
    monkeypatch.setattr(api.state.llm_server, "stop", lambda: stopped.append("server"))
    api.state.speakers.close = lambda: stopped.append("speakers")
    _meeting(api.state.storage)
    _write_audio(api.state.storage.notes_dir, "m1", "system")

    asyncio.run(api.state.shutdown())
    asyncio.run(api.state.shutdown())  # a second request changes nothing

    assert sorted(stopped) == ["server", "speakers"]
    assert api.post("/api/recording/start", json={}).status_code == 503
    # Nothing new is redone once closing has begun
    api.state.redo.add("m1")
    assert api.state.redo.wait_idle(10)
    assert _state(api.state.storage) == "pending"
    assert api.state.transcriber.calls == []


def test_idle_watch_shuts_down_and_exits(api, monkeypatch):
    calls: list = []
    monkeypatch.setattr(api.main, "IDLE_POLL_SECONDS", 0.01)
    monkeypatch.setattr(api.main, "_exit_soon", lambda: calls.append("exit"))

    class Now:
        def should_exit(self, clients, recording):
            return True

    async def _watch():
        await asyncio.wait_for(api.main._watch_pages(Now()), 10)

    asyncio.run(_watch())

    assert api.state.closing
    for _ in range(100):
        if calls:
            break
        asyncio.run(asyncio.sleep(0.02))
    assert calls == ["exit"]


@pytest.mark.parametrize("when", ["speakers", "transcribing"])
def test_interrupted_redo_stays_pending(tmp_path, when):
    storage = MarkdownStorage(tmp_path / "notes")
    _meeting(storage)
    path = _write_audio(storage.notes_dir, "m1", "system")
    stages: list = []

    def _progress(stage, value):
        stages.append(stage)
        if stage == when:
            raise Interrupted()

    run_redo(
        "m1",
        storage,
        FakeTranscriber(),
        FakeSpeakers(),
        VoiceStore(storage.notes_dir / "speakers.json"),
        AppSettings(notes_dir=str(storage.notes_dir)),
        _progress,
    )

    assert _state(storage) == "pending"
    assert path.exists()
    assert "failed" not in stages


class SleepingDiarizer:
    def __init__(self, models_dir):
        pass

    def diarize(self, audio, on_progress=None):
        import time

        time.sleep(60)


def test_closing_terminates_the_diarization_child(tmp_path):
    speakers = IsolatedSpeakers(tmp_path)
    speakers.diarizer_class = SleepingDiarizer
    raised: list = []

    def _diarize():
        try:
            speakers.diarize(np.zeros(16000, dtype=np.float32))
        except BaseException as exc:
            raised.append(exc)

    thread = Thread(target=_diarize)
    thread.start()
    for _ in range(200):
        if speakers.children():
            break
        time.sleep(0.05)
    [child] = speakers.children()

    speakers.close()
    thread.join(20)

    assert not thread.is_alive() and not child.is_alive()
    assert isinstance(raised[0], Interrupted)
    with pytest.raises(Interrupted):
        speakers.diarize(np.zeros(16000, dtype=np.float32))


def test_saved_audio_downloads_as_one_mp3(api):
    _meeting(api.state.storage)
    assert api.get("/api/meetings/m1/audio").status_code == 404

    _write_audio(api.state.storage.notes_dir, "m1", "system")
    response = api.get("/api/meetings/m1/audio")

    assert response.status_code == 200
    assert response.headers["content-type"] == "audio/mpeg"
    assert ".mp3" in response.headers["content-disposition"]
    assert len(response.content) > 1000
    assert api.get("/api/meetings/nope/audio").status_code == 404
