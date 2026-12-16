"""Prompt budgets. The engine is fake."""
from __future__ import annotations

import asyncio

from backend.llm import Engine, estimate_tokens
from backend.storage import TranscriptSegment
from backend.summarizer import Summarizer

BUDGET = 12000


class FakeEngine(Engine):
    id = label = "fake"

    def __init__(self, reply="made-up part summary"):
        self.reply = reply
        self.prompts: list[tuple[str, str]] = []

    def available(self):
        return True

    async def stream(self, system, prompt):
        self.prompts.append((system, prompt))
        yield self.reply(prompt) if callable(self.reply) else self.reply

    def sizes(self):
        return [estimate_tokens(s) + estimate_tokens(p) for s, p in self.prompts]


def _segments(texts):
    return [
        TranscriptSegment(timestamp=i * 5, source="system", speaker="Speaker 1", text=t)
        for i, t in enumerate(texts)
    ]


def _run(agen):
    async def _collect():
        return "".join([t async for t in agen])

    return asyncio.run(_collect())


def _long_chinese(lines=620, width=100):
    return _segments(["我們今天討論預算" * (width // 8) + "的問題" for _ in range(lines)])


def test_long_chinese_meeting_stays_in_budget():
    engine = FakeEngine()
    segments = _long_chinese()
    assert sum(len(s.text) for s in segments) >= 60000
    summarizer = Summarizer(engine)

    _run(summarizer.stream_notes(segments, "meeting", jottings="記下來" * 3000, custom_instructions="重點" * 3000))
    asyncio.run(summarizer.generate_title(segments, "fallback"))
    _run(summarizer.stream_answer("預算是多少？" * 2000, "筆記" * 20000, segments, "記下來" * 9000))

    assert len(engine.prompts) > 5
    assert max(engine.sizes()) < BUDGET


def test_one_enormous_line_stays_in_budget():
    engine = FakeEngine()

    _run(Summarizer(engine).stream_notes(_segments(["中" * 60000])))

    assert max(engine.sizes()) < BUDGET
    sent = "".join(p for _, p in engine.prompts[:-1])
    assert sent.count("中") == 60000  # every part was summarized, nothing was cut away


def test_parts_that_do_not_shrink_still_end_within_budget():
    engine = FakeEngine(reply=lambda prompt: prompt)  # echoes its input

    _run(Summarizer(engine).stream_notes(_long_chinese()))

    assert max(engine.sizes()) < BUDGET
    assert len(engine.prompts) < 60


def test_short_meeting_is_summarized_in_one_go():
    engine = FakeEngine(reply="made-up notes")

    out = _run(Summarizer(engine).stream_notes(_segments(["hello there"]), jottings="my jotting"))

    assert out == "made-up notes"
    [(_, prompt)] = engine.prompts
    assert "[00:00:00] Speaker 1: hello there" in prompt and "my jotting" in prompt


def test_nothing_to_summarize_asks_no_engine():
    engine = FakeEngine()

    assert "No transcript" in _run(Summarizer(engine).stream_notes([]))
    assert engine.prompts == []


def test_ask_on_a_long_meeting_sends_the_matching_parts():
    engine = FakeEngine()
    texts = [f"filler talk number {i} about nothing in particular " * 8 for i in range(600)]
    texts[450] = "the launch deadline is the ninth of March"
    texts[300] = "預算上限是三萬元"

    for question, expected in (("When is the launch deadline?", "ninth of March"), ("預算上限？", "三萬元")):
        _run(Summarizer(engine).stream_answer(question, "made-up notes", _segments(texts)))
        _, prompt = engine.prompts[-1]
        assert expected in prompt and "made-up notes" in prompt and question in prompt
    assert max(engine.sizes()) < BUDGET


def test_title_is_cleaned_and_failures_fall_back():
    async def _title(reply):
        return await Summarizer(FakeEngine(reply)).generate_title(_segments(["hi"]), "fallback")

    def _boom(prompt):
        raise RuntimeError("made-up")

    assert asyncio.run(_title('"Made-up Planning Sync."\nextra')) == "Made-up Planning Sync"
    assert asyncio.run(_title("")) == "fallback"
    assert asyncio.run(_title(_boom)) == "fallback"
