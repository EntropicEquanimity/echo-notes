from __future__ import annotations

import hashlib
import io

import pytest
from docx import Document

from backend.export import build_export, safe_filename
from backend.storage import MeetingRecord, TranscriptSegment


def _meeting(**overrides):
    defaults = dict(
        id="m1",
        title="測試 Meeting",
        created_at="2024-01-15T10:00:00",
        notes="## Summary\n- Action item",
        transcript=[
            TranscriptSegment(
                timestamp=0.0,
                source="whisper",
                speaker="Alice",
                text="你好世界",
                lang="zh",
            ),
            TranscriptSegment(
                timestamp=5.5,
                source="whisper",
                speaker="Bob",
                text="El niño comía",
                lang="es",
            ),
        ],
    )
    defaults.update(overrides)
    return MeetingRecord(**defaults)


# ── safe_filename ──────────────────────────────────────────────────────


def test_safe_filename_chinese_title():
    assert safe_filename("測試 Meeting", "txt") == "測試 Meeting.txt"


def test_safe_filename_reserved():
    assert safe_filename("CON", "pdf") == "_CON.pdf"


def test_safe_filename_empty():
    assert safe_filename("...<>", "md") == "meeting.md"


# ── txt / md contain special chars ────────────────────────────────────


def test_txt_utf8_sig_and_special_chars():
    data, fname = build_export(_meeting(), "both", "txt")
    assert fname == "測試 Meeting.txt"
    assert data.startswith(b"\xef\xbb\xbf")
    text = data.decode("utf-8-sig")
    assert "你好世界" in text
    assert "El niño comía" in text


def test_md_contains_special_chars():
    data, fname = build_export(_meeting(), "both", "md")
    assert fname == "測試 Meeting.md"
    text = data.decode("utf-8")
    assert "你好世界" in text
    assert "El niño comía" in text


# ── srt timing ─────────────────────────────────────────────────────────


def test_srt_timestamps():
    data, _ = build_export(_meeting(), "transcript", "srt")
    text = data.decode("utf-8")
    assert "00:00:00,000 --> 00:00:05,500" in text
    assert "00:00:05,500 --> 00:00:12,500" in text


# ── docx opens ─────────────────────────────────────────────────────────


def test_docx_opens_with_unicode():
    data, fname = build_export(_meeting(), "both", "docx")
    assert fname == "測試 Meeting.docx"
    doc = Document(io.BytesIO(data))
    full = "\n".join(p.text for p in doc.paragraphs)
    assert "你好世界" in full
    assert "El niño comía" in full


# ── pdf header + long CJK line ─────────────────────────────────────────


def test_pdf_header_and_long_cjk():
    long_text = "中文測試" * 75  # 300 chars, no spaces
    m = _meeting(
        transcript=[
            TranscriptSegment(
                timestamp=0.0, source="whisper", speaker="A", text=long_text, lang="zh"
            )
        ]
    )
    data, _ = build_export(m, "transcript", "pdf")
    assert data[:4] == b"%PDF"


# ── translation keyed by sha1 ──────────────────────────────────────────


def test_translation_mode():
    seg_text = "你好世界"
    key = hashlib.sha1(seg_text.encode("utf-8")).hexdigest()
    trans = {key: "Hello World"}
    data, _ = build_export(
        _meeting(), "transcript", "txt", translation=trans, lang_mode="translation"
    )
    text = data.decode("utf-8-sig")
    assert "Hello World" in text
    assert seg_text not in text


def test_both_mode():
    seg_text = "你好世界"
    key = hashlib.sha1(seg_text.encode("utf-8")).hexdigest()
    trans = {key: "Hello World"}
    data, _ = build_export(
        _meeting(), "transcript", "txt", translation=trans, lang_mode="both"
    )
    text = data.decode("utf-8-sig")
    assert seg_text in text
    assert "Hello World" in text


# ── errors ─────────────────────────────────────────────────────────────


def test_invalid_format():
    with pytest.raises(ValueError, match="Unknown format"):
        build_export(_meeting(), "transcript", "xyz")


def test_srt_requires_transcript_content():
    with pytest.raises(ValueError, match="SRT format requires"):
        build_export(_meeting(), "notes", "srt")


def test_lang_mode_requires_translation():
    with pytest.raises(ValueError, match="lang_mode requires"):
        build_export(_meeting(), "transcript", "txt", lang_mode="translation")
