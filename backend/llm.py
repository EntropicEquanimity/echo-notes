"""The AI engines behind summaries, titles and questions: a local server or an installed CLI tool.

Transcripts are untrusted text. A prompt goes to a tool on stdin or in a file, never on a command
line, and each tool runs in an empty temporary folder held to the most it can be held back.
Flags checked against each tool's --help: claude 2.1, cursor-agent 2026.12, grok 1.0, agy 1.5.
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import AsyncIterator, Optional

import httpx

from .config import AppSettings
from .llm_server import SPAWN_FLAGS, KillJob, LlamaServer, ServerError, is_loopback

logger = logging.getLogger("echo_notes.llm")

# httpx logs every request address at INFO, and a Discord webhook address is a password
logging.getLogger("httpx").setLevel(logging.WARNING)

CLI_TIMEOUT = 600.0
popen = subprocess.Popen  # replaced by tests

_CJK_RE = re.compile(
    "[⺀-鿿가-힯豈-﫿＀-￯\U00020000-\U0003ffff]"
)
CHARS_PER_TOKEN = 3.5  # everything that is not CJK


def estimate_tokens(text: str) -> int:
    """A rough, generous token count: CJK characters count 1 each, others 1 per 3.5."""
    cjk = len(_CJK_RE.findall(text))
    return cjk + math.ceil((len(text) - cjk) / CHARS_PER_TOKEN)


def token_cost(char: str) -> float:
    return 1.0 if _CJK_RE.match(char) else 1.0 / CHARS_PER_TOKEN


class EngineError(RuntimeError):
    """An engine could not answer; the message is shown to the user."""


class Engine:
    id: str = ""
    label: str = ""
    company: Optional[str] = None  # who receives the transcript; None for the local server
    warning: Optional[str] = None

    @property
    def model_name(self) -> str:
        return self.label

    def available(self) -> bool:
        raise NotImplementedError

    def stream(self, system: str, prompt: str) -> AsyncIterator[str]:
        raise NotImplementedError


# --- the local server ---


class ThinkFilter:
    """Removes <think>...</think> from text that arrives in pieces."""

    def __init__(self) -> None:
        self._buffer = ""
        self._inside = False
        self._started = False

    def feed(self, text: str) -> str:
        self._buffer += text
        out: list[str] = []
        while True:
            tag = "</think>" if self._inside else "<think>"
            at = self._buffer.find(tag)
            if at >= 0:
                if not self._inside:
                    out.append(self._buffer[:at])
                self._buffer = self._buffer[at + len(tag) :]
                self._inside = not self._inside
                continue
            # Keep back what could be the start of a tag
            keep = next(
                (n for n in range(len(tag) - 1, 0, -1) if self._buffer.endswith(tag[:n])), 0
            )
            cut = len(self._buffer) - keep
            if not self._inside:
                out.append(self._buffer[:cut])
            self._buffer = self._buffer[cut:]
            return self._emit("".join(out))

    def flush(self) -> str:
        rest = "" if self._inside else self._buffer
        self._buffer = ""
        return self._emit(rest)

    def _emit(self, text: str) -> str:
        if not self._started:
            text = text.lstrip()
            self._started = bool(text)
        return text


class LocalEngine(Engine):
    """Any OpenAI-compatible server, by default llama.cpp on this PC."""

    id = "local"
    label = "Local"

    def __init__(
        self,
        url: str,
        model: str,
        server: Optional[LlamaServer] = None,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.server = server
        self._transport = transport

    @property
    def model_name(self) -> str:
        return self.model

    def available(self) -> bool:
        return True

    async def stream(self, system: str, prompt: str) -> AsyncIterator[str]:
        if self.server is not None:
            try:
                await asyncio.to_thread(self.server.ensure)
            except ServerError as exc:
                raise EngineError(str(exc)) from exc
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "stream": True,
            "temperature": 0.25,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        think = ThinkFilter()
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(CLI_TIMEOUT, connect=10.0),
                transport=self._transport,
                trust_env=not is_loopback(self.url),  # never through a proxy to this PC
            ) as client:
                async with client.stream(
                    "POST", f"{self.url}/chat/completions", json=payload
                ) as response:
                    if response.status_code >= 400:
                        detail = (await response.aread()).decode("utf-8", "replace")[:300]
                        raise EngineError(
                            f"The local AI server answered {response.status_code}: {detail}"
                        )
                    async for line in response.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        data = line[5:].strip()
                        if data == "[DONE]":
                            break
                        event = _json_line(data)
                        if event.get("error"):
                            raise EngineError(f"The local AI server failed: {event['error']}")
                        for choice in event.get("choices") or []:
                            text = think.feed((choice.get("delta") or {}).get("content") or "")
                            if text:
                                yield text
        except httpx.ConnectError as exc:
            raise EngineError(
                f"The local AI server at {self.url} is not answering. "
                "Start it, or set a server start command in Settings."
            ) from exc
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise EngineError(f"The local AI server failed: {exc or type(exc).__name__}") from exc
        rest = think.flush()
        if rest:
            yield rest


# --- command-line tools ---


def _json_line(line: str) -> dict:
    try:
        event = json.loads(line)
    except ValueError:
        return {}
    return event if isinstance(event, dict) else {}


def _content_text(message: dict) -> str:
    return "".join(
        part.get("text", "")
        for part in (message.get("content") or [])
        if isinstance(part, dict) and part.get("type") == "text"
    )


class Reply:
    """What a tool's output lines have said so far."""

    def __init__(self) -> None:
        self.final = ""  # the whole answer, used when no pieces of it were streamed
        self.error = ""
        self.pieces = ""  # streamed since the last whole message
        self.count = 0


class CliEngine(Engine):
    """An installed AI command-line tool. Subclasses say how to run it and read it."""

    program: str = ""  # the .exe's name, where it is not the id

    def executable(self) -> Optional[list[str]]:
        """The program to run, never through a shell; None if it is not installed."""
        found = shutil.which(f"{self.program or self.id}.exe")
        return [found] if found else None

    def available(self) -> bool:
        return self.executable() is not None

    def build(
        self, exe: list[str], scratch: Path, work: Path, text: str
    ) -> tuple[list[str], bytes, dict[str, str]]:
        """(argv, stdin, extra environment). `work` is the tool's folder; `scratch` is outside it."""
        raise NotImplementedError

    def read(self, event: dict, reply: Reply) -> str:
        """New text in one line of output."""
        raise NotImplementedError

    async def stream(self, system: str, prompt: str) -> AsyncIterator[str]:
        exe = self.executable()
        if not exe:
            raise EngineError(f"{self.label} is not installed.")
        with tempfile.TemporaryDirectory(prefix="echo-notes-", ignore_cleanup_errors=True) as tmp:
            scratch = Path(tmp)
            work = scratch / "work"
            work.mkdir()
            argv, stdin, env = self.build(exe, scratch, work, f"{system}\n\n{prompt}")
            async for text in self._run(argv, stdin, env, work):
                yield text

    async def _run(self, argv, stdin, env, work) -> AsyncIterator[str]:
        job = KillJob()
        try:
            process = popen(
                argv,
                cwd=str(work),
                env={**os.environ, **env},
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                creationflags=SPAWN_FLAGS,
            )
        except OSError as exc:
            job.close()
            raise EngineError(f"Could not start {self.label}: {exc}") from exc

        loop = asyncio.get_running_loop()
        lines: asyncio.Queue[bytes] = asyncio.Queue()
        errors = bytearray()

        def _feed() -> None:
            try:
                process.stdin.write(stdin)
                process.stdin.close()
            except OSError:
                pass  # it gave up early; its exit code and stderr say why

        def _read() -> None:
            try:
                for line in process.stdout:
                    loop.call_soon_threadsafe(lines.put_nowait, line)
            except (OSError, ValueError):
                pass
            finally:
                try:
                    loop.call_soon_threadsafe(lines.put_nowait, b"")
                except RuntimeError:
                    pass  # the loop is gone

        def _drain() -> None:
            try:
                for line in process.stderr:
                    errors.extend(line)
                    del errors[:-4000]
            except (OSError, ValueError):
                pass

        threads = [threading.Thread(target=t, daemon=True) for t in (_feed, _read, _drain)]
        reply = Reply()
        emitted = False
        try:
            job.adopt(process.pid)
            for thread in threads:
                thread.start()
            deadline = loop.time() + CLI_TIMEOUT
            while True:
                try:
                    line = await asyncio.wait_for(lines.get(), max(0.0, deadline - loop.time()))
                except TimeoutError:
                    raise EngineError(
                        f"{self.label} took longer than {CLI_TIMEOUT / 60:g} minutes."
                    ) from None
                if not line:
                    break
                text = self.read(_json_line(line.decode("utf-8", "replace")), reply)
                if reply.error:
                    raise EngineError(f"{self.label} failed: {reply.error}")
                if text:
                    emitted = True
                    yield text

            try:
                code = await asyncio.to_thread(process.wait, 10)
            except subprocess.TimeoutExpired:
                code = 0
            threads[2].join(2)
            if code:
                detail = errors.decode("utf-8", "replace").strip()[-400:]
                raise EngineError(f"{self.label} failed: {detail or f'exit code {code}'}")
            if not emitted:
                if not reply.final:
                    raise EngineError(f"{self.label} returned nothing.")
                yield reply.final
        finally:
            job.close()  # the tool and anything it started
            try:
                if process.poll() is None:
                    process.kill()
                process.wait(5)  # so the folder can be removed
            except (OSError, subprocess.TimeoutExpired):
                logger.warning("%s did not stop", self.label, exc_info=True)


class ClaudeEngine(CliEngine):
    id = "claude"
    label = "Claude"
    company = "Anthropic"

    def build(self, exe, scratch, work, text):
        argv = [
            *exe, "-p",
            "--tools", "",
            "--strict-mcp-config",
            "--safe-mode",
            "--no-session-persistence",
            "--disable-slash-commands",
            "--output-format", "stream-json",
            "--include-partial-messages",
            "--verbose",
        ]
        return argv, text.encode("utf-8"), {}

    def read(self, event, reply):
        if event.get("type") == "stream_event":
            delta = (event.get("event") or {}).get("delta") or {}
            return delta.get("text", "") if delta.get("type") == "text_delta" else ""
        if event.get("type") == "result":
            if event.get("is_error"):
                reply.error = str(event.get("result") or event.get("subtype") or "unknown error")
            reply.final = str(event.get("result") or "")
        return ""


def _read_warning(company: str) -> str:
    return (
        "A line in a transcript could trick this tool into reading a file on your PC "
        f"and sending it to {company}."
    )


class CursorEngine(CliEngine):
    id = "cursor"
    label = "Cursor"
    company = "Cursor"
    warning = _read_warning("Cursor")

    _VERSION_RE = re.compile(r"(\d{4})\.(\d{1,2})\.(\d{1,2})(-\d{2}-\d{2}-\d{2})?-[a-f0-9]+")

    def executable(self):
        """Its own node and script: the .cmd and .ps1 launchers would parse the command line."""
        local = os.environ.get("LOCALAPPDATA")
        if not local:
            return None
        versions = []
        for folder in Path(local, "cursor-agent", "versions").glob("*"):
            match = self._VERSION_RE.fullmatch(folder.name)
            if match:
                order = (*(int(match.group(i)) for i in (1, 2, 3)), folder.name)
                versions.append((order, folder))
        for _, folder in sorted(versions, reverse=True):
            node, script = folder / "node.exe", folder / "index.js"
            if node.is_file() and script.is_file():
                return [str(node), str(script)]
        return None

    def build(self, exe, scratch, work, text):
        # Project permissions replace the user's: nothing is pre-approved and every tool is denied
        config = work / ".cursor" / "cli.json"
        config.parent.mkdir()
        denied = ["Shell(*)", "Read(**)", "Write(**)", "WebFetch(*)", "Mcp(*:*)"]
        config.write_text(
            json.dumps({"permissions": {"allow": [], "deny": denied}}), encoding="utf-8"
        )
        argv = [
            *exe, "-p",
            "--mode", "ask",
            "--trust",  # the folder is ours and holds only the file above
            "--output-format", "stream-json",
            "--stream-partial-output",
        ]
        return argv, text.encode("utf-8"), {"CURSOR_INVOKED_AS": "cursor-agent"}

    def read(self, event, reply):
        if event.get("type") == "assistant" and "timestamp_ms" in event:
            if "model_call_id" in event:
                return ""
            text = _content_text(event.get("message") or {})
            if reply.count > 1 and text == reply.pieces:
                reply.pieces, reply.count = "", 0  # the whole message again
                return ""
            reply.pieces += text
            reply.count += 1
            return text
        if event.get("type") == "result":
            if event.get("is_error"):
                reply.error = str(event.get("result") or event.get("subtype") or "unknown error")
            reply.final = str(event.get("result") or "")
        return ""


class GrokEngine(CliEngine):
    id = "grok"
    label = "Grok"
    company = "xAI"

    def build(self, exe, scratch, work, text):
        # It does not read stdin; the file sits outside its working folder
        prompt_file = scratch / "prompt.txt"
        prompt_file.write_text(text, encoding="utf-8")
        argv = [
            *exe,
            "--prompt-file", str(prompt_file),
            "--verbatim",
            "--tools", "",
            "--deny", "*",  # every tool, MCP included, whatever --tools "" leaves
            "--disable-web-search",
            "--no-subagents",
            "--no-plan",
            "--permission-mode", "dontAsk",
            "--output-format", "streaming-json",
            "--no-auto-update",
        ]
        return argv, b"", {"GROK_MEMORY": "0"}

    def read(self, event, reply):
        if event.get("type") == "text":
            return str(event.get("data") or "")
        if event.get("type") == "error":
            reply.error = str(event.get("message") or "unknown error")
        return ""


class AntigravityEngine(CliEngine):
    id = "antigravity"
    label = "Antigravity"
    program = "agy"
    company = "Google"
    warning = _read_warning("Google")

    _DENIED = [
        "command(*)", "unsandboxed(*)", "read_file(*)", "write_file(*)",
        "read_url(*)", "execute_url(*)", "mcp(*)",
    ]

    def build(self, exe, scratch, work, text):
        settings = {"permissions": {"allow": [], "deny": self._DENIED}}
        argv = [
            *exe,
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--mode", "plan",
            "--disable-slash-commands",
            "--settings", json.dumps(settings),
        ]
        message = {"event": "user", "message": {"content": text}}
        return argv, (json.dumps(message) + "\n").encode("utf-8"), {}

    def read(self, event, reply):
        if event.get("event") == "step_update":
            return str((event.get("step_update") or {}).get("text_delta") or "")
        if event.get("event") == "result":
            result = event.get("result") or {}
            if result.get("status") == "ERROR":
                reply.error = str(result.get("error") or "unknown error")
            reply.final = str(result.get("response") or "")
        return ""


def engines(settings: AppSettings, server: Optional[LlamaServer] = None) -> dict[str, Engine]:
    """Every engine by id, installed or not."""
    local = LocalEngine(settings.llm_url, settings.llm_model, server)
    tools = (ClaudeEngine(), CursorEngine(), GrokEngine(), AntigravityEngine())
    return {engine.id: engine for engine in (local, *tools)}
