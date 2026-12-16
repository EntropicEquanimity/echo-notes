"""Notes, titles and answers from a transcript, within a 16k context. The AI is an Engine."""
from __future__ import annotations

import logging
import re
from typing import AsyncIterator

from .llm import Engine, estimate_tokens, token_cost
from .storage import TranscriptSegment, format_timestamp

logger = logging.getLogger("echo_notes.summarizer")

INPUT_TOKENS = 9000  # anything longer is summarized in parts
PART_TOKENS = 7000
PASSAGE_TOKENS = 600  # how finely a long meeting is searched for an answer
MAX_REDUCE_PASSES = 3
# What the user adds is capped too, so the whole prompt stays in budget
JOTTINGS_TOKENS = 3000
INSTRUCTIONS_TOKENS = 500
NOTES_TOKENS = 3000
ASK_JOTTINGS_TOKENS = 1000
QUESTION_TOKENS = 1000

_WORD_RE = re.compile(r"[^\W_\u2e80-\u9fff\uac00-\ud7af]{3,}")
_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]+")
_STOPWORDS = frozenset(
    "the and are was were with that this what when who how did does about for from have has will "
    "they them there their our you your any all can could would should meeting".split()
)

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


def truncate_to_tokens(text: str, limit: int) -> str:
    if estimate_tokens(text) <= limit:
        return text
    cost = 0.0
    for index, char in enumerate(text):
        cost += token_cost(char)
        if cost > limit - 2:
            return text[:index] + "..."
    return text


def _cut_line(line: str, limit: int) -> list[str]:
    """Split one line that is longer than the budget, at a space where there is one nearby."""
    pieces = []
    while estimate_tokens(line) > limit:
        cost, end = 0.0, 0
        while cost + token_cost(line[end]) <= limit - 1:
            cost += token_cost(line[end])
            end += 1
        space = line.rfind(" ", int(end * 0.8), end)
        if space > 0:
            end = space + 1
        pieces.append(line[:end])
        line = line[end:]
    pieces.append(line)
    return pieces


def split_by_tokens(text: str, limit: int) -> list[str]:
    """Pieces of at most `limit` tokens, broken between lines where possible."""
    parts: list[str] = []
    current: list[str] = []
    size = 0
    for line in text.split("\n"):
        for piece in _cut_line(line, limit):
            cost = estimate_tokens(piece) + 1
            if current and size + cost > limit:
                parts.append("\n".join(current))
                current, size = [], 0
            current.append(piece)
            size += cost
    if current:
        parts.append("\n".join(current))
    return parts


def _search_terms(question: str) -> set[str]:
    lowered = question.lower()
    terms = {w for w in _WORD_RE.findall(lowered) if w not in _STOPWORDS}
    for run in _CJK_RUN_RE.findall(lowered):
        # Chinese has no spaces, so pairs of characters stand in for words
        terms.update(run[i : i + 2] for i in range(max(1, len(run) - 1)))
    return terms


def matching_passages(transcript: str, question: str, limit: int) -> str:
    """The parts of a long transcript that best match the question's words, in meeting order."""
    passages = split_by_tokens(transcript, PASSAGE_TOKENS)
    terms = _search_terms(question)
    scores = []
    for passage in passages:
        lowered = passage.lower()
        scores.append(sum(min(lowered.count(term), 3) for term in terms))

    # With nothing to go on for the rest, sample the whole meeting evenly
    fits = max(1, limit // PASSAGE_TOKENS)
    spread = {int(i * len(passages) / fits) for i in range(fits)}
    order = sorted(range(len(passages)), key=lambda i: (-scores[i], i not in spread, i))

    chosen: list[int] = []
    used = 0
    for index in order:
        cost = estimate_tokens(passages[index]) + 3
        if used + cost <= limit:
            chosen.append(index)
            used += cost

    out: list[str] = []
    previous = -1
    for index in sorted(chosen):
        if index != previous + 1:
            out.append("...")
        out.append(passages[index])
        previous = index
    if previous != len(passages) - 1:
        out.append("...")
    return "\n".join(out)


class Summarizer:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine

    @staticmethod
    def format_transcript_for_llm(segments: list[TranscriptSegment]) -> str:
        lines = []
        for seg in segments:
            ts = format_timestamp(seg.timestamp)
            lines.append(f"[{ts}] {seg.speaker}: {seg.text}")
        return "\n".join(lines)

    async def _complete(self, prompt: str, system: str) -> str:
        return "".join([token async for token in self.engine.stream(system, prompt)]).strip()

    async def generate_title(
        self, segments: list[TranscriptSegment], fallback: str = "Meeting Notes"
    ) -> str:
        snippet = self.format_transcript_for_llm(segments)[:3000]
        if not snippet.strip():
            return fallback
        prompt = (
            "Generate a concise, clear title (3 to 7 words, no quotes, no markdown, no trailing period) "
            "for the following meeting or audio transcript:\n\n"
            f"{snippet}\n\nTitle:"
        )
        try:
            title = await self._complete(prompt, "You write short, factual titles.")
            title = title.splitlines()[0].strip().strip('"\'*#`').rstrip(".")
            if 2 <= len(title) <= 80:
                return title
        except Exception as exc:
            logger.warning("Title generation failed: %s", exc)
        return fallback

    async def _condense(self, text: str, limit: int, system: str) -> str:
        """Summarize in parts, again if needed, until the text fits `limit` tokens."""
        for _ in range(MAX_REDUCE_PASSES):
            if estimate_tokens(text) <= limit:
                return text
            chunks = split_by_tokens(text, PART_TOKENS)
            parts = []
            for number, chunk in enumerate(chunks, start=1):
                prompt = (
                    f"Summarize part {number} of {len(chunks)} of a longer transcript. "
                    "Preserve all key points, names, numbers, decisions, action items, and questions:"
                    f"\n\n{chunk}"
                )
                parts.append(f"### Part {number}\n{await self._complete(prompt, system)}")
            shrunk = "\n\n".join(parts)
            if estimate_tokens(shrunk) >= estimate_tokens(text):
                text = shrunk
                break  # asking again would not help
            text = shrunk
        # Give every part its share rather than losing the end of the meeting
        parts = split_by_tokens(text, PART_TOKENS)
        if estimate_tokens(text) <= limit:
            return text
        share = max(1, limit // len(parts) - 2)
        return truncate_to_tokens("\n".join(truncate_to_tokens(p, share) for p in parts), limit)

    async def stream_notes(
        self,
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

        jottings = truncate_to_tokens(jottings.strip(), JOTTINGS_TOKENS)
        custom = truncate_to_tokens(custom_instructions.strip(), INSTRUCTIONS_TOKENS)
        limit = INPUT_TOKENS - estimate_tokens(jottings) - estimate_tokens(custom)
        source_material = await self._condense(transcript_text, limit, system_prompt)

        prompt_parts = [template["instructions"]]
        if custom:
            prompt_parts.append(f"\nAdditional user focus instructions:\n{custom}")
        if jottings:
            prompt_parts.append(
                "\nUser's live jottings during the session (prioritize and expand these with transcript context):\n"
                f"{jottings}"
            )
        prompt_parts.append(f"\nTranscript:\n{source_material}")

        async for token in self.engine.stream(system_prompt, "\n".join(prompt_parts)):
            yield token

    async def stream_answer(
        self,
        question: str,
        notes: str,
        segments: list[TranscriptSegment],
        jottings: str = "",
    ) -> AsyncIterator[str]:
        transcript_text = self.format_transcript_for_llm(segments)
        question = truncate_to_tokens(question.strip(), QUESTION_TOKENS)
        total = sum(map(estimate_tokens, (transcript_text, notes, jottings, question)))
        if total > INPUT_TOKENS:
            notes = truncate_to_tokens(notes, NOTES_TOKENS)
            jottings = truncate_to_tokens(jottings, ASK_JOTTINGS_TOKENS)
            room = INPUT_TOKENS - sum(map(estimate_tokens, (notes, jottings, question)))
            if estimate_tokens(transcript_text) > room:
                transcript_text = matching_passages(transcript_text, question, room)

        system_prompt = (
            "You are Echo Notes Assistant. Answer the user's question accurately and concisely "
            "based ONLY on the meeting notes and transcript provided. Cite timestamps like [00:04:12] "
            "when relevant. If the answer isn't in the meeting, say so clearly. "
            "A long transcript is given as selected parts, with ... between them."
        )
        prompt = (
            f"Meeting Notes:\n{notes or '(none)'}\n\n"
            f"User Jottings:\n{jottings or '(none)'}\n\n"
            f"Transcript:\n{transcript_text or '(none)'}\n\n"
            f"Question: {question}\n\nAnswer:"
        )
        async for token in self.engine.stream(system_prompt, prompt):
            yield token
