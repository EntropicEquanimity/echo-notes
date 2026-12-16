from __future__ import annotations

import asyncio
import json
import logging
import os
import shutil
import subprocess
from pathlib import Path
from typing import AsyncIterator, Optional

import httpx

from .storage import TranscriptSegment, format_timestamp

logger = logging.getLogger("echo_notes.summarizer")

NOTE_TEMPLATES: dict[str, dict[str, str]] = {
    "meeting": {
        "name": "Standard Meeting Notes",
        "description": "Executive summary, key discussion points, decisions, action items, and open questions.",
        "instructions": """Produce well-structured Markdown meeting notes with these exact sections:
## Executive Summary
A concise 2-4 sentence overview of the meeting's purpose and main outcome.

## Key Discussion Points
- Organize main topics with clear bullet points and concrete details from the conversation.

## Decisions Made
- List concrete decisions agreed upon (write "_None explicitly decided._" if none).

## Action Items
- [ ] **Owner (or Unassigned):** Specific action item (include deadline if mentioned).

## Open Questions & Follow-ups
- List unresolved items, blockers, or topics deferred to a future meeting.""",
    },
    "executive": {
        "name": "Executive Brief",
        "description": "High-signal TL;DR, core takeaways, decisions, and strategic next steps.",
        "instructions": """Produce a crisp, high-signal Executive Brief in Markdown with these sections:
## TL;DR
2-3 high-impact sentences capturing the bottom line.

## Key Takeaways
- 3-6 sharp bullet points focused on outcomes, risks, and insights rather than play-by-play chatter.

## Decisions & Commitments
- Concrete approvals, directions, or commitments made.

## Next Steps
- [ ] Prioritized follow-up actions with owners where known.""",
    },
    "one_on_one": {
        "name": "1-on-1 Check-in",
        "description": "Wins & highlights, discussion topics, blockers, feedback, and next steps.",
        "instructions": """Produce thoughtful 1-on-1 meeting notes in Markdown with these sections:
## Summary
Brief 2-sentence summary of the conversation.

## Highlights & Wins
- Key progress, accomplishments, or positive updates shared.

## Topics & Feedback
- Main subjects discussed, alignment points, and feedback exchanged.

## Challenges & Blockers
- Obstacles, concerns, or areas where support is needed.

## Action Items
- [ ] **Owner:** Follow-up commitment.""",
    },
    "lecture": {
        "name": "Lecture / Video / Podcast",
        "description": "Structured study notes with core concepts, detailed explanations, and takeaways.",
        "instructions": """Produce clean, study-ready Markdown notes from this talk, video, or lecture with these sections:
## Overview
A concise summary of the topic and core thesis.

## Core Concepts & Breakdown
- Break down the main ideas, frameworks, or arguments clearly using sub-bullets where helpful.

## Key Insights & Takeaways
- The most memorable, actionable, or surprising lessons.

## Notable References & Terms
- Tools, books, names, concepts, or data points mentioned.""",
    },
    "technical": {
        "name": "Technical / Engineering Sync",
        "description": "Goals, architecture decisions, trade-offs, risks, action items, and open questions.",
        "instructions": """Produce precise engineering meeting notes in Markdown with these sections:
## Context & Goal
Brief overview of the technical problem or project discussed.

## Architecture & Technical Decisions
- Specific designs, APIs, tools, or approaches agreed upon.

## Trade-offs, Risks & Constraints
- Performance, reliability, timeline, or technical debt considerations mentioned.

## Action Items
- [ ] **Owner:** Engineering task or investigation.

## Open Technical Questions
- Unresolved specs, dependencies, or items needing follow-up.""",
    },
}


def _find_ollama_executable() -> Optional[str]:
    found = shutil.which("ollama")
    if found:
        return found
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidate = Path(local_app) / "Programs" / "Ollama" / "ollama.exe"
    if candidate.exists():
        return str(candidate)
    return None


class OllamaSummarizer:
    def __init__(self, base_url: str = "http://127.0.0.1:11434") -> None:
        self.base_url = base_url.rstrip("/")

    def set_base_url(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    async def check_status(self) -> dict:
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
                models = [m["name"] for m in data.get("models", [])]
                return {
                    "connected": True,
                    "url": self.base_url,
                    "models": models,
                    "ollama_installed": _find_ollama_executable() is not None,
                    "error": None,
                }
        except Exception as exc:
            return {
                "connected": False,
                "url": self.base_url,
                "models": [],
                "ollama_installed": _find_ollama_executable() is not None,
                "error": str(exc),
            }

    async def ensure_running(self) -> dict:
        status = await self.check_status()
        if status["connected"]:
            return status

        exe = _find_ollama_executable()
        if not exe:
            return status

        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            startupinfo = None
            if hasattr(subprocess, "STARTUPINFO"):
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                startupinfo.wShowWindow = 0  # SW_HIDE
            subprocess.Popen(
                [exe, "serve"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
                startupinfo=startupinfo,
            )
            for _ in range(16):
                await asyncio.sleep(0.5)
                status = await self.check_status()
                if status["connected"]:
                    logger.info("Started local Ollama server automatically.")
                    return status
        except Exception as exc:
            logger.warning("Failed to auto-start Ollama: %s", exc)
            status["error"] = str(exc)
        return status

    @staticmethod
    def format_transcript_for_llm(segments: list[TranscriptSegment]) -> str:
        lines = []
        for seg in segments:
            ts = format_timestamp(seg.timestamp)
            lines.append(f"[{ts}] {seg.speaker}: {seg.text}")
        return "\n".join(lines)

    async def _generate_complete(self, model: str, prompt: str, system: str = "") -> str:
        payload = {
            "model": model,
            "prompt": prompt,
            "system": system,
            "stream": False,
            "options": {"temperature": 0.25},
        }
        async with httpx.AsyncClient(timeout=180.0) as client:
            resp = await client.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            return str(resp.json().get("response", "")).strip()

    async def _stream_generate(
        self, model: str, prompt: str, system: str = ""
    ) -> AsyncIterator[str]:
        payload = {
            "model": model,
            "prompt": prompt,
            "system": system,
            "stream": True,
            "options": {"temperature": 0.25},
        }
        async with httpx.AsyncClient(timeout=300.0) as client:
            async with client.stream(
                "POST", f"{self.base_url}/api/generate", json=payload
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    token = obj.get("response", "")
                    if token:
                        yield token
                    if obj.get("done"):
                        break

    async def generate_title(
        self, model: str, transcript_text: str, fallback: str = "Meeting Notes"
    ) -> str:
        snippet = transcript_text[:3000]
        if not snippet.strip():
            return fallback
        prompt = (
            "Generate a concise, clear title (3 to 7 words, no quotes, no markdown, no trailing period) "
            "for the following meeting or audio transcript:\n\n"
            f"{snippet}\n\nTitle:"
        )
        try:
            title = await self._generate_complete(model, prompt)
            title = title.splitlines()[0].strip().strip('"\'*#`').rstrip(".")
            if 2 <= len(title) <= 80:
                return title
        except Exception as exc:
            logger.warning("Title generation failed: %s", exc)
        return fallback

    async def stream_notes(
        self,
        model: str,
        segments: list[TranscriptSegment],
        template_id: str = "meeting",
        jottings: str = "",
        custom_instructions: str = "",
    ) -> AsyncIterator[str]:
        transcript_text = self.format_transcript_for_llm(segments)
        if not transcript_text.strip() and not jottings.strip():
            yield "_No transcript or jottings available to summarize._"
            return

        template = NOTE_TEMPLATES.get(template_id, NOTE_TEMPLATES["meeting"])
        system_prompt = (
            "You are Echo Notes, an expert executive assistant and note-taker. "
            "Write accurate, crisp, well-organized Markdown notes strictly grounded in the provided transcript "
            "(and the user's jottings, if given). Never invent facts, names, or decisions not present in the source. "
            "Note that 'You' is the user who recorded the meeting and 'System Audio' is other speakers or audio playback. "
            "Output ONLY the Markdown notes with no preamble or conversational filler."
        )

        # Handle very long meetings with Map-Reduce chunking
        source_material = transcript_text
        if len(transcript_text) > 14000:
            chunk_size = 10000
            chunks = [
                transcript_text[i : i + chunk_size]
                for i in range(0, len(transcript_text), chunk_size)
            ]
            partial_summaries: list[str] = []
            for idx, chunk in enumerate(chunks, start=1):
                map_prompt = (
                    f"Summarize part {idx} of {len(chunks)} of a longer transcript. "
                    "Preserve all key points, names, numbers, decisions, action items, and questions:\n\n"
                    f"{chunk}"
                )
                part = await self._generate_complete(model, map_prompt, system=system_prompt)
                partial_summaries.append(f"### Part {idx}\n{part}")
            source_material = "\n\n".join(partial_summaries)

        prompt_parts = [template["instructions"]]
        if custom_instructions.strip():
            prompt_parts.append(
                f"\nAdditional user focus instructions:\n{custom_instructions.strip()}"
            )
        if jottings.strip():
            prompt_parts.append(
                "\nUser's live jottings during the session (prioritize and expand these with transcript context):\n"
                f"{jottings.strip()}"
            )
        prompt_parts.append(f"\nTranscript:\n{source_material}")
        full_prompt = "\n".join(prompt_parts)

        async for token in self._stream_generate(model, full_prompt, system=system_prompt):
            yield token

    async def stream_answer(
        self,
        model: str,
        question: str,
        notes: str,
        segments: list[TranscriptSegment],
        jottings: str = "",
    ) -> AsyncIterator[str]:
        transcript_text = self.format_transcript_for_llm(segments)
        # Keep most relevant slice within safe local context size
        if len(transcript_text) > 18000:
            transcript_text = transcript_text[:18000] + "\n...[transcript truncated]..."

        system_prompt = (
            "You are Echo Notes Assistant. Answer the user's question accurately and concisely "
            "based ONLY on the meeting notes and transcript provided. Cite timestamps like [00:04:12] "
            "when relevant. If the answer isn't in the meeting, say so clearly."
        )
        prompt = (
            f"Meeting Notes:\n{notes or '(none)'}\n\n"
            f"User Jottings:\n{jottings or '(none)'}\n\n"
            f"Transcript:\n{transcript_text or '(none)'}\n\n"
            f"Question: {question}\n\nAnswer:"
        )
        async for token in self._stream_generate(model, prompt, system=system_prompt):
            yield token
