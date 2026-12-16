from __future__ import annotations

import hashlib
import re
from pathlib import Path

from .storage import MeetingRecord, format_timestamp

_WINDOWS_FONTS = Path(r"C:\Windows\Fonts")
_RESERVED = re.compile(
    r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])$", re.IGNORECASE
)


def safe_filename(title: str, ext: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", title)
    name = re.sub(r"\s+", " ", name).strip(" .")
    if not name:
        name = "meeting"
    if len(name) > 80:
        name = name[:80].rstrip(" .")
    if _RESERVED.match(name):
        name = "_" + name
    return f"{name}.{ext}"


def _resolve_text(seg, translation: dict[str, str] | None, lang_mode: str) -> str:
    if lang_mode == "original":
        return seg.text
    key = hashlib.sha1(seg.text.encode("utf-8")).hexdigest()
    translated = translation.get(key) if translation else None
    if lang_mode == "translation":
        return translated if translated else seg.text
    # both
    if translated:
        return f"{seg.text}\n{translated}"
    return seg.text


def _build_srt(meeting: MeetingRecord, translation: dict[str, str] | None, lang_mode: str) -> str:
    segs = meeting.transcript
    lines: list[str] = []
    for i, seg in enumerate(segs):
        start = seg.timestamp
        if i + 1 < len(segs):
            end = segs[i + 1].timestamp
        else:
            end = start + 7.0
        end = max(end, start + 1.0)
        end = min(end, start + 7.0)
        lines.append(str(i + 1))
        lines.append(f"{_fmt_srt_time(start)} --> {_fmt_srt_time(end)}")
        lines.append(f"{seg.speaker}: {_resolve_text(seg, translation, lang_mode)}")
        lines.append("")
    return "\n".join(lines)


def _fmt_srt_time(seconds: float) -> str:
    total, ms = divmod(int(round(seconds * 1000)), 1000)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _build_txt(meeting: MeetingRecord, content: str, translation: dict[str, str] | None, lang_mode: str) -> str:
    parts: list[str] = [meeting.title, meeting.created_at[:10]]
    if content in ("notes", "both"):
        parts.append("")
        parts.append("Notes")
        parts.append(meeting.notes)
    if content in ("transcript", "both"):
        parts.append("")
        parts.append("Transcript")
        for seg in meeting.transcript:
            ts = format_timestamp(seg.timestamp)
            parts.append(f"[{ts}] {seg.speaker}: {_resolve_text(seg, translation, lang_mode)}")
    return "\n".join(parts)


def _build_md(meeting: MeetingRecord, content: str, translation: dict[str, str] | None, lang_mode: str) -> str:
    parts: list[str] = [f"# {meeting.title}", "", meeting.created_at[:10]]
    if content in ("notes", "both"):
        parts.append("")
        parts.append("## Notes")
        parts.append(meeting.notes)
    if content in ("transcript", "both"):
        parts.append("")
        parts.append("## Transcript")
        for seg in meeting.transcript:
            ts = format_timestamp(seg.timestamp)
            parts.append(f"- **[{ts}] {seg.speaker}:** {_resolve_text(seg, translation, lang_mode)}")
    return "\n".join(parts)


def _build_docx(meeting: MeetingRecord, content: str, translation: dict[str, str] | None, lang_mode: str) -> bytes:
    from docx import Document
    from docx.oxml.ns import qn

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    rpr = style.element.get_or_add_rPr()
    rpr.rFonts.set(qn("w:eastAsia"), "Microsoft JhengHei")

    doc.add_heading(meeting.title, level=1)
    doc.add_paragraph(meeting.created_at[:10])

    if content in ("notes", "both"):
        doc.add_heading("Notes", level=2)
        for line in meeting.notes.split("\n"):
            stripped = line.strip()
            if stripped.startswith("#"):
                level = len(stripped) - len(stripped.lstrip("#"))
                text = stripped[level:].strip()
                doc.add_heading(text, level=min(level, 9))
            elif stripped.startswith("- ") or stripped.startswith("* "):
                text = stripped[2:]
                text = text.replace("[ ] ", "\u2610 ").replace("[x] ", "\u2611 ").replace("[X] ", "\u2611 ")
                text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
                doc.add_paragraph(text, style="List Bullet")
            else:
                text = re.sub(r"\*\*(.*?)\*\*", r"\1", stripped)
                if text:
                    doc.add_paragraph(text)

    if content in ("transcript", "both"):
        doc.add_heading("Transcript", level=2)
        for seg in meeting.transcript:
            ts = format_timestamp(seg.timestamp)
            text = _resolve_text(seg, translation, lang_mode)
            doc.add_paragraph(f"[{ts}] {seg.speaker}: {text}")

    import io
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _build_pdf(meeting: MeetingRecord, content: str, translation: dict[str, str] | None, lang_mode: str) -> bytes:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.add_font("main", fname=str(_WINDOWS_FONTS / "arial.ttf"))
    pdf.add_font("cjk", fname=str(_WINDOWS_FONTS / "msjh.ttc"))
    pdf.set_fallback_fonts(["cjk"])
    pdf.add_page()

    def _write(text: str, size: int = 12, h: float | None = None) -> None:
        pdf.set_font("main", size=size)
        if h is None:
            h = size * 0.5
        pdf.multi_cell(0, h, text, new_x="LMARGIN", new_y="NEXT")

    _write(meeting.title, size=20, h=10)
    _write(meeting.created_at[:10], size=12, h=6)

    if content in ("notes", "both"):
        pdf.ln(4)
        _write("Notes", size=16, h=8)
        for line in meeting.notes.split("\n"):
            stripped = line.strip()
            if stripped.startswith("#"):
                level = len(stripped) - len(stripped.lstrip("#"))
                text = stripped[level:].strip()
                sz = max(12, 20 - level * 2)
                _write(text, size=sz, h=sz * 0.5)
            elif stripped.startswith("- ") or stripped.startswith("* "):
                text = stripped[2:]
                text = text.replace("[ ] ", "\u2610 ").replace("[x] ", "\u2611 ").replace("[X] ", "\u2611 ")
                text = re.sub(r"\*\*(.*?)\*\*", r"\1", text)
                _write(f"  \u2022 {text}", size=12, h=6)
            else:
                text = re.sub(r"\*\*(.*?)\*\*", r"\1", stripped)
                if text:
                    _write(text, size=12, h=6)

    if content in ("transcript", "both"):
        pdf.ln(4)
        _write("Transcript", size=16, h=8)
        for seg in meeting.transcript:
            ts = format_timestamp(seg.timestamp)
            text = _resolve_text(seg, translation, lang_mode)
            _write(f"[{ts}] {seg.speaker}: {text}", size=12, h=6)

    return bytes(pdf.output())


def build_export(
    meeting: MeetingRecord,
    content: str,
    fmt: str,
    translation: dict[str, str] | None = None,
    lang_mode: str = "original",
) -> tuple[bytes, str]:
    if content not in ("notes", "transcript", "both"):
        raise ValueError(f"Unknown content: {content!r}")
    if fmt not in ("txt", "md", "docx", "pdf", "srt"):
        raise ValueError(f"Unknown format: {fmt!r}")
    if lang_mode not in ("original", "translation", "both"):
        raise ValueError(f"Unknown lang_mode: {lang_mode!r}")
    if fmt == "srt" and content != "transcript":
        raise ValueError("SRT format requires content='transcript'")
    if lang_mode != "original" and not translation:
        raise ValueError("lang_mode requires a translation dict")

    filename = safe_filename(meeting.title, fmt)

    if fmt == "srt":
        data = _build_srt(meeting, translation, lang_mode).encode("utf-8")
    elif fmt == "txt":
        data = b"\xef\xbb\xbf" + _build_txt(meeting, content, translation, lang_mode).encode("utf-8")
    elif fmt == "md":
        data = _build_md(meeting, content, translation, lang_mode).encode("utf-8")
    elif fmt == "docx":
        data = _build_docx(meeting, content, translation, lang_mode)
    elif fmt == "pdf":
        data = _build_pdf(meeting, content, translation, lang_mode)
    else:
        raise ValueError(f"Unknown format: {fmt!r}")

    return data, filename
