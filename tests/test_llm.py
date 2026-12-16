"""AI engines and the local server. CLI tools and HTTP replies are faked; no prompt leaves."""
from __future__ import annotations

import asyncio
import io
import json
import os
import socket
import subprocess
import sys
import textwrap
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import httpx
import pytest

from backend import llm, llm_server
from backend.config import AppSettings
from backend.llm import CliEngine, EngineError, LocalEngine, engines, estimate_tokens
from backend.llm_server import LlamaServer

CLI_IDS = ["claude", "cursor", "grok", "antigravity"]
SECRET = 'made-up transcript line & echo "pwned" %PATH%'


def _ask(engine, system="made-up system", prompt=SECRET):
    async def _collect():
        return [t async for t in engine.stream(system, prompt)]

    return "".join(asyncio.run(_collect()))


def test_engine_ids_and_notes():
    found = engines(AppSettings())

    assert list(found) == ["local", "claude", "cursor", "grok", "antigravity"]
    assert (found["local"].company, found["local"].warning) == (None, None)
    assert found["claude"].company == "Anthropic" and found["claude"].warning is None
    assert found["grok"].company == "xAI" and found["grok"].warning is None
    for engine_id, company in (("cursor", "Cursor"), ("antigravity", "Google")):
        assert found[engine_id].company == company
        assert found[engine_id].warning == (
            "A line in a transcript could trick this tool into reading a file on your PC "
            f"and sending it to {company}."
        )


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("中文會議" * 10) == 40
    assert estimate_tokens("a" * 35) == 10
    assert estimate_tokens("中" * 5 + "a" * 7) == 7


# --- command-line engines ---

_REPLIES = {
    "claude": [
        {"type": "system", "subtype": "init"},
        {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "made-up "}}},
        {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "hmm"}}},
        {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "reply"}}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "made-up reply"}]}},
        {"type": "result", "subtype": "success", "is_error": False, "result": "made-up reply"},
    ],
    "cursor": [
        {"type": "system", "subtype": "init"},
        {"type": "user", "message": {"content": [{"type": "text", "text": "the prompt"}]}},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "made-up "}]}, "timestamp_ms": 1},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "reply"}]}, "timestamp_ms": 2},
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "made-up reply"}]}},
        {"type": "result", "subtype": "success", "is_error": False, "result": "made-up reply"},
    ],
    "grok": [
        {"type": "thought", "data": "hmm"},
        {"type": "text", "data": "made-up "},
        {"type": "text", "data": "reply"},
        {"type": "end", "stopReason": "end_turn"},
    ],
    "antigravity": [
        {"event": "init", "init": {}},
        {"event": "step_update", "step_update": {"text_delta": "made-up "}},
        {"event": "step_update", "step_update": {"text_delta": "reply"}},
        {"event": "result", "result": {"status": "SUCCESS", "response": "made-up reply"}},
    ],
}


class _Stdin(io.BytesIO):
    def close(self):  # keep what was written readable
        pass


class FakeProcess:
    pid = 0

    def __init__(self, argv, cwd, env, lines, code=0, stderr=b""):
        self.argv, self.cwd, self.env = argv, Path(cwd), env
        self.stdin = _Stdin()
        self.stdout = io.BytesIO(b"".join(json.dumps(x).encode() + b"\n" for x in lines))
        self.stderr = io.BytesIO(stderr)
        self.returncode = code
        # What the tool could see on disk while it ran
        self.files = {
            p.relative_to(self.cwd.parent).as_posix(): p.read_text(encoding="utf-8")
            for p in self.cwd.parent.rglob("*")
            if p.is_file()
        }

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        pass


@pytest.fixture
def fake_tools(monkeypatch):
    """Every CLI engine "installed", with processes that answer from a script."""
    started: list[FakeProcess] = []
    script: dict = {"lines": None, "code": 0, "stderr": b""}

    def _popen(argv, cwd=None, env=None, **kwargs):
        engine_id = script["engine"]
        lines = _REPLIES[engine_id] if script["lines"] is None else script["lines"]
        started.append(FakeProcess(argv, cwd, env, lines, script["code"], script["stderr"]))
        return started[-1]

    monkeypatch.setattr(llm, "popen", _popen)
    for cls in (CliEngine, llm.CursorEngine):
        monkeypatch.setattr(cls, "executable", lambda self: [f"C:\\tools\\{self.id}.exe"])
    return started, script


def _sent_text(engine_id, process):
    """The prompt as the tool received it: stdin, or the file it was told to read."""
    if engine_id == "grok":
        path = Path(process.argv[process.argv.index("--prompt-file") + 1])
        return process.files[path.relative_to(process.cwd.parent).as_posix()]
    data = process.stdin.getvalue().decode("utf-8")
    if engine_id == "antigravity":
        message = json.loads(data)
        assert message["event"] == "user" and data.endswith("\n") and data.count("\n") == 1
        return message["message"]["content"]
    return data


@pytest.mark.parametrize("engine_id", CLI_IDS)
def test_cli_prompt_not_in_argv(fake_tools, engine_id):
    started, script = fake_tools
    script["engine"] = engine_id

    reply = _ask(engines(AppSettings())[engine_id])

    assert reply == "made-up reply"
    [process] = started
    command_line = " ".join(process.argv)
    assert "pwned" not in command_line and "made-up" not in command_line
    assert not any(a.lower().endswith((".cmd", ".bat", ".ps1", "cmd.exe", "powershell.exe")) for a in process.argv)
    assert _sent_text(engine_id, process) == f"made-up system\n\n{SECRET}"
    assert not process.cwd.exists()  # the temporary folder is removed afterwards
    in_work_folder = [name for name in process.files if name.startswith("work/")]
    assert in_work_folder == (["work/.cursor/cli.json"] if engine_id == "cursor" else [])


def _flag(argv, name):
    return argv[argv.index(name) + 1]


def test_cli_flags_hold_each_tool_back(fake_tools):
    started, script = fake_tools
    for engine_id in CLI_IDS:
        script["engine"] = engine_id
        _ask(engines(AppSettings())[engine_id])
    claude, cursor, grok, agy = started

    assert _flag(claude.argv, "--tools") == ""
    assert {"-p", "--strict-mcp-config", "--safe-mode", "--no-session-persistence"} <= set(claude.argv)

    assert _flag(grok.argv, "--tools") == "" and _flag(grok.argv, "--deny") == "*"
    assert {"--disable-web-search", "--no-subagents"} <= set(grok.argv)

    assert _flag(cursor.argv, "--mode") == "ask" and "-p" in cursor.argv
    assert not {"-f", "--force", "--yolo", "--approve-mcps"} & set(cursor.argv)
    denied = json.loads(cursor.files["work/.cursor/cli.json"])["permissions"]
    assert denied["allow"] == []
    assert {"Shell(*)", "Read(**)", "Write(**)", "WebFetch(*)", "Mcp(*:*)"} <= set(denied["deny"])

    assert _flag(agy.argv, "--mode") == "plan"
    permissions = json.loads(_flag(agy.argv, "--settings"))["permissions"]
    assert permissions["allow"] == []
    assert {"command(*)", "read_file(*)", "write_file(*)", "read_url(*)", "mcp(*)"} <= set(
        permissions["deny"]
    )
    assert "--dangerously-skip-permissions" not in agy.argv


def test_cli_failure_is_reported(fake_tools):
    _, script = fake_tools
    script.update(engine="claude", lines=[], code=1, stderr=b"made-up: not signed in\n")

    with pytest.raises(EngineError, match="not signed in"):
        _ask(engines(AppSettings())["claude"])


@pytest.mark.parametrize(
    "engine_id, line",
    [
        ("claude", {"type": "result", "is_error": True, "result": "made-up quota"}),
        ("grok", {"type": "error", "message": "made-up quota"}),
        ("antigravity", {"event": "result", "result": {"status": "ERROR", "error": "made-up quota"}}),
    ],
)
def test_cli_error_line_is_reported(fake_tools, engine_id, line):
    _, script = fake_tools
    script.update(engine=engine_id, lines=[line])

    with pytest.raises(EngineError, match="made-up quota"):
        _ask(engines(AppSettings())[engine_id])


def test_reply_without_partial_text_uses_the_final_result(fake_tools):
    _, script = fake_tools
    script.update(engine="claude", lines=[{"type": "result", "is_error": False, "result": "whole"}])

    assert _ask(engines(AppSettings())["claude"]) == "whole"


def test_cli_timeout_kills_the_tool(monkeypatch, tmp_path):
    class Slow(CliEngine):
        id = label = "slow"

        def executable(self):
            return [sys.executable]

        def build(self, exe, scratch, work, text):
            return [*exe, "-c", "import time; time.sleep(60)"], b"", {}

    monkeypatch.setattr(llm, "CLI_TIMEOUT", 0.5)
    started = time.monotonic()

    with pytest.raises(EngineError, match="longer than"):
        _ask(Slow())

    assert time.monotonic() - started < 20


def test_missing_tool_is_not_offered(monkeypatch, tmp_path):
    monkeypatch.setattr(llm.shutil, "which", lambda name: None)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    found = engines(AppSettings())

    assert [e.id for e in found.values() if e.available()] == ["local"]
    with pytest.raises(EngineError, match="not installed"):
        _ask(found["claude"])


def test_cursor_runs_its_newest_version_without_a_shell(monkeypatch, tmp_path):
    for name in ("2026.9.30-abc123", "2026.12.04-0f0f0f", "not-a-version"):
        folder = tmp_path / "cursor-agent" / "versions" / name
        folder.mkdir(parents=True)
        (folder / "node.exe").write_bytes(b"")
        (folder / "index.js").write_bytes(b"")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    node, script = engines(AppSettings())["cursor"].executable()

    assert Path(node).name == "node.exe" and Path(script).name == "index.js"
    assert Path(node).parent.name == "2026.12.04-0f0f0f"


# --- the local engine ---


def _sse(*deltas):
    lines = [f"data: {json.dumps({'choices': [{'delta': d}]})}\n\n" for d in deltas]
    return "".join(lines) + "data: [DONE]\n\n"


def _local(handler):
    return LocalEngine(
        "http://127.0.0.1:1/v1", "made-up-model", transport=httpx.MockTransport(handler)
    )


def test_thinking_removed():
    requests: list[httpx.Request] = []

    def _handler(request):
        requests.append(request)
        return httpx.Response(
            200,
            text=_sse(
                {"role": "assistant"},
                {"reasoning_content": "secret reasoning"},
                {"content": "<thi"},
                {"content": "nk>first"},
                {"content": " thoughts</th"},
                {"content": "ink>\n\nThe <b>"},
                {"content": "answer</b>"},
                {"content": " <th"},
            ),
        )

    assert _ask(_local(_handler)) == "The <b>answer</b> <th"
    body = json.loads(requests[0].content)
    assert str(requests[0].url) == "http://127.0.0.1:1/v1/chat/completions"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["stream"] is True and body["model"] == "made-up-model"
    assert body["messages"] == [
        {"role": "system", "content": "made-up system"},
        {"role": "user", "content": SECRET},
    ]


@pytest.mark.parametrize("status", [404, 500])
def test_local_server_error_is_reported(status):
    with pytest.raises(EngineError, match=str(status)):
        _ask(_local(lambda request: httpx.Response(status, text="made-up")))


def test_local_server_down_is_explained():
    def _refuse(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(EngineError, match="not answering"):
        _ask(_local(_refuse))


# --- the local server ---


class _Models(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'{"data": []}')

    def log_message(self, *args):
        pass


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _listening(port):
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def test_stop_leaves_foreign_server(tmp_path, monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Models)
    Thread(target=server.serve_forever, daemon=True).start()
    started: list = []
    monkeypatch.setattr(llm_server.subprocess, "Popen", lambda *a, **k: started.append(a))
    try:
        ours = LlamaServer(str(tmp_path / "start.cmd"), f"http://127.0.0.1:{server.server_port}/v1")

        ours.ensure()
        ours.stop()

        assert started == []
        assert _listening(server.server_port)
    finally:
        server.shutdown()
        server.server_close()


def _fake_server_script(folder: Path, port: int) -> Path:
    """A .cmd that runs a child that listens, like a llama.cpp start script."""
    script = folder / "fake server.py"
    script.write_text(
        textwrap.dedent(
            f"""
            from http.server import BaseHTTPRequestHandler, HTTPServer

            class Models(BaseHTTPRequestHandler):
                def do_GET(self):
                    self.send_response(200)
                    self.end_headers()

            HTTPServer(("127.0.0.1", {port}), Models).serve_forever()
            """
        ),
        encoding="utf-8",
    )
    command = folder / "start server.cmd"
    command.write_text(f'@echo off\n"{sys.executable}" "{script}"\n', encoding="utf-8")
    return command


@pytest.mark.skipif(os.name != "nt", reason="Windows job objects")
@pytest.mark.parametrize("quoted", [True, False], ids=["quoted", "bare-path"])
def test_stop_kills_the_started_tree(tmp_path, quoted):
    port = _free_port()
    command = _fake_server_script(tmp_path, port)
    server = LlamaServer(f'"{command}"' if quoted else str(command), f"http://127.0.0.1:{port}/v1")
    try:
        server.ensure()
        assert _listening(port)
        server.ensure()  # already running: nothing more is started
    finally:
        server.stop()

    for _ in range(20):
        if not _listening(port):
            break
        time.sleep(0.2)
    assert not _listening(port)


@pytest.mark.skipif(os.name != "nt", reason="Windows job objects")
def test_server_that_exits_at_once_is_reported(tmp_path):
    command = tmp_path / "broken.cmd"
    command.write_text("@exit /b 3\n", encoding="utf-8")
    server = LlamaServer(str(command), f"http://127.0.0.1:{_free_port()}/v1")

    with pytest.raises(llm_server.ServerError, match="stopped"):
        server.ensure()


def test_no_start_command_starts_nothing(monkeypatch):
    started: list = []
    monkeypatch.setattr(llm_server.subprocess, "Popen", lambda *a, **k: started.append(a))

    LlamaServer("", f"http://127.0.0.1:{_free_port()}/v1").ensure()

    assert started == []


def test_stopped_server_does_not_start_again(tmp_path, monkeypatch):
    started: list = []
    monkeypatch.setattr(llm_server.subprocess, "Popen", lambda *a, **k: started.append(a))
    server = LlamaServer(str(tmp_path / "start.cmd"), f"http://127.0.0.1:{_free_port()}/v1")
    server.stop()

    with pytest.raises(llm_server.ServerError):
        server.ensure()
    assert started == []
