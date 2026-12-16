from __future__ import annotations

import json
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import yaml
from pydantic import BaseModel, Field


class TranscriptSegment(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])
    timestamp: float  # seconds from start of meeting
    source: str  # "system" | "mic" | "file"
    speaker: str  # "System Audio" | "You" | custom
    text: str
    lang: str = ""


class MeetingRecord(BaseModel):
    id: str
    title: str
    created_at: str
    duration_seconds: float = 0.0
    template: str = "meeting"
    model: str = ""
    whisper_model: str = ""
    sources: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    notes: str = ""
    jottings: str = ""
    transcript: list[TranscriptSegment] = Field(default_factory=list)
    audio_file: Optional[str] = None
    # Reserved for future visual/slide captures
    visual_captures: list[dict[str, Any]] = Field(default_factory=list)
    file_path: Optional[str] = None


class MeetingSummaryItem(BaseModel):
    id: str
    title: str
    created_at: str
    duration_seconds: float
    template: str
    tags: list[str]
    preview: str
    segment_count: int
    has_notes: bool
    file_path: str


def format_timestamp(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def parse_timestamp(ts_str: str) -> float:
    parts = [int(p) for p in ts_str.strip().split(":")]
    if len(parts) == 3:
        return float(parts[0] * 3600 + parts[1] * 60 + parts[2])
    if len(parts) == 2:
        return float(parts[0] * 60 + parts[1])
    return 0.0


def slugify(text: str, max_len: int = 48) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    if not slug:
        slug = "meeting"
    return slug[:max_len].rstrip("-")


def clean_name(name: str) -> str:
    """A speaker name that cannot break a transcript line or inject markup."""
    return " ".join(re.sub(r"[*:<>]", " ", str(name or "")).split())[:60].strip()


def generate_meeting_id() -> str:
    now = datetime.now()
    return f"{now.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"


_TRANSCRIPT_LINE_RE = re.compile(
    r"^-\s+\*\*\[(\d{1,2}:\d{2}(?::\d{2})?)\]\s+([^*]+?):\*\*\s*(.*)$"
)
# Which channel a line came from, kept apart from the (renameable) speaker name
_LINE_META_RE = re.compile(r"\s*<!-- src:(\w+)(?: lang:([\w-]+))? -->$")


def safe_id(meeting_id: str) -> str:
    """A meeting id that cannot leave the folder it is used as a file name in."""
    return re.sub(r'[\\/:*?"<>|]', "_", str(meeting_id))


class Sidecar:
    """App data about one meeting that does not belong in its Markdown file."""

    def __init__(self, notes_dir: str | Path, meeting_id: str) -> None:
        self.path = Path(notes_dir) / ".echo" / f"{safe_id(meeting_id)}.json"

    def load(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(data), encoding="utf-8")
        tmp_path.replace(self.path)

    def delete(self) -> None:
        self.path.unlink(missing_ok=True)


class MarkdownStorage:
    """Stores each meeting as a clean, Obsidian/VS Code-friendly Markdown file."""

    def __init__(self, notes_dir: str | Path):
        self.notes_dir = Path(notes_dir)
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        # Held around every access; callers take it too for read-modify-write
        self.lock = threading.RLock()

    def set_notes_dir(self, notes_dir: str | Path) -> None:
        self.notes_dir = Path(notes_dir)
        self.notes_dir.mkdir(parents=True, exist_ok=True)

    def _find_file_by_id(self, meeting_id: str) -> Optional[Path]:
        if not self.notes_dir.exists():
            return None
        for md_file in self.notes_dir.glob("*.md"):
            try:
                head = md_file.read_text(encoding="utf-8", errors="ignore")[:1200]
                if f"id: {meeting_id}" in head or f'id: "{meeting_id}"' in head:
                    return md_file
            except Exception:
                continue
        return None

    def _build_filename(self, meeting: MeetingRecord) -> Path:
        try:
            dt = datetime.fromisoformat(meeting.created_at)
            prefix = dt.strftime("%Y-%m-%d_%H-%M")
        except Exception:
            prefix = datetime.now().strftime("%Y-%m-%d_%H-%M")
        slug = slugify(meeting.title)
        candidate = self.notes_dir / f"{prefix}_{slug}.md"
        if candidate.exists():
            # Avoid colliding with another meeting's file
            existing = self._parse_file(candidate)
            if existing and existing.id != meeting.id:
                candidate = self.notes_dir / f"{prefix}_{slug}_{meeting.id[-6:]}.md"
        return candidate

    def _serialize(self, meeting: MeetingRecord) -> str:
        frontmatter = {
            "id": meeting.id,
            "title": meeting.title,
            "created_at": meeting.created_at,
            "duration_seconds": round(float(meeting.duration_seconds), 1),
            "template": meeting.template,
            "model": meeting.model,
            "whisper_model": meeting.whisper_model,
            "sources": meeting.sources,
            "tags": meeting.tags,
            "audio_file": meeting.audio_file,
            "visual_captures": meeting.visual_captures,
        }
        yaml_str = yaml.safe_dump(
            frontmatter, sort_keys=False, allow_unicode=True
        ).strip()

        parts = [
            "---",
            yaml_str,
            "---",
            "",
            f"# {meeting.title}",
            "",
            "<!-- NOTES_START -->",
            meeting.notes.strip() if meeting.notes.strip() else "_No summary generated yet._",
            "<!-- NOTES_END -->",
            "",
        ]

        if meeting.jottings.strip():
            parts.extend(
                [
                    "<!-- JOTTINGS_START -->",
                    "## My Jottings",
                    "",
                    meeting.jottings.strip(),
                    "<!-- JOTTINGS_END -->",
                    "",
                ]
            )

        parts.append("<!-- TRANSCRIPT_START -->")
        parts.append("## Transcript")
        parts.append("")
        if meeting.transcript:
            for seg in meeting.transcript:
                ts = format_timestamp(seg.timestamp)
                clean_text = " ".join(seg.text.splitlines()).strip()
                speaker = clean_name(seg.speaker) or "Speaker"
                lang = f" lang:{seg.lang}" if seg.lang else ""
                parts.append(
                    f"- **[{ts}] {speaker}:** {clean_text} <!-- src:{seg.source}{lang} -->"
                )
        else:
            parts.append("_No transcript recorded._")
        parts.append("<!-- TRANSCRIPT_END -->")
        parts.append("")

        return "\n".join(parts)

    def _parse_file(self, path: Path) -> Optional[MeetingRecord]:
        try:
            raw = path.read_text(encoding="utf-8")
        except Exception:
            return None

        meta: dict[str, Any] = {}
        body = raw
        if raw.startswith("---"):
            parts = raw.split("---", 2)
            if len(parts) >= 3:
                try:
                    meta = yaml.safe_load(parts[1]) or {}
                except Exception:
                    meta = {}
                body = parts[2]

        meeting_id = str(meta.get("id") or path.stem)
        title = str(meta.get("title") or path.stem)
        created_at = str(
            meta.get("created_at")
            or datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds")
        )

        # Extract NOTES block
        notes = ""
        notes_match = re.search(
            r"<!-- NOTES_START -->\s*(.*?)\s*<!-- NOTES_END -->",
            body,
            flags=re.DOTALL,
        )
        if notes_match:
            notes = notes_match.group(1).strip()
            if notes == "_No summary generated yet._":
                notes = ""
        else:
            # Fallback for externally created markdown files
            notes = body.strip()

        # Extract JOTTINGS block
        jottings = ""
        jottings_match = re.search(
            r"<!-- JOTTINGS_START -->\s*(.*?)\s*<!-- JOTTINGS_END -->",
            body,
            flags=re.DOTALL,
        )
        if jottings_match:
            j_text = jottings_match.group(1).strip()
            j_text = re.sub(r"^##\s+My Jottings\s*", "", j_text).strip()
            jottings = j_text

        # Extract TRANSCRIPT block
        transcript: list[TranscriptSegment] = []
        transcript_match = re.search(
            r"<!-- TRANSCRIPT_START -->\s*(.*?)\s*<!-- TRANSCRIPT_END -->",
            body,
            flags=re.DOTALL,
        )
        if transcript_match:
            t_block = transcript_match.group(1)
            for idx, line in enumerate(t_block.splitlines()):
                m = _TRANSCRIPT_LINE_RE.match(line.strip())
                if m:
                    ts_str, speaker, text = m.groups()
                    source = "mic" if speaker.strip().lower() == "you" else "system"
                    lang = ""
                    meta_match = _LINE_META_RE.search(text)
                    if meta_match:
                        source, lang = meta_match.group(1), meta_match.group(2) or ""
                        text = text[: meta_match.start()]
                    transcript.append(
                        TranscriptSegment(
                            id=f"seg-{idx}",
                            timestamp=parse_timestamp(ts_str),
                            source=source,
                            speaker=speaker.strip(),
                            text=text.strip(),
                            lang=lang,
                        )
                    )

        return MeetingRecord(
            id=meeting_id,
            title=title,
            created_at=created_at,
            duration_seconds=float(meta.get("duration_seconds") or 0.0),
            template=str(meta.get("template") or "meeting"),
            model=str(meta.get("model") or ""),
            whisper_model=str(meta.get("whisper_model") or ""),
            sources=list(meta.get("sources") or []),
            tags=list(meta.get("tags") or []),
            notes=notes,
            jottings=jottings,
            transcript=transcript,
            audio_file=meta.get("audio_file"),
            visual_captures=list(meta.get("visual_captures") or []),
            file_path=str(path),
        )

    def save(self, meeting: MeetingRecord) -> MeetingRecord:
        with self.lock:
            return self._save(meeting)

    def _save(self, meeting: MeetingRecord) -> MeetingRecord:
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        existing_path = self._find_file_by_id(meeting.id)
        target_path = self._build_filename(meeting)

        content = self._serialize(meeting)
        # Atomic-style write via temp file in same directory
        tmp_path = target_path.with_suffix(".md.tmp")
        tmp_path.write_text(content, encoding="utf-8")
        tmp_path.replace(target_path)

        if existing_path and existing_path != target_path and existing_path.exists():
            try:
                existing_path.unlink()
            except Exception:
                pass

        meeting.file_path = str(target_path)
        return meeting

    def get(self, meeting_id: str) -> Optional[MeetingRecord]:
        with self.lock:
            return self._get(meeting_id)

    def _get(self, meeting_id: str) -> Optional[MeetingRecord]:
        path = self._find_file_by_id(meeting_id)
        if not path:
            return None
        return self._parse_file(path)

    def delete(self, meeting_id: str) -> bool:
        with self.lock:
            return self._delete(meeting_id)

    def _delete(self, meeting_id: str) -> bool:
        path = self._find_file_by_id(meeting_id)
        if not path:
            return False
        path.unlink(missing_ok=True)
        return True

    def list_meetings(self, query: str = "") -> list[MeetingSummaryItem]:
        with self.lock:
            return self._list_meetings(query)

    def _list_meetings(self, query: str) -> list[MeetingSummaryItem]:
        self.notes_dir.mkdir(parents=True, exist_ok=True)
        q = query.strip().lower()
        items: list[MeetingSummaryItem] = []

        for md_file in self.notes_dir.glob("*.md"):
            rec = self._parse_file(md_file)
            if not rec:
                continue

            if q:
                haystack = " ".join(
                    [
                        rec.title,
                        " ".join(rec.tags),
                        rec.notes,
                        rec.jottings,
                        " ".join(s.text for s in rec.transcript),
                    ]
                ).lower()
                if q not in haystack:
                    continue

            # Build clean preview snippet
            preview_source = rec.notes or " ".join(s.text for s in rec.transcript[:4])
            preview_clean = re.sub(r"[#*_`>\[\]]+", "", preview_source)
            preview_clean = " ".join(preview_clean.split())[:150]

            items.append(
                MeetingSummaryItem(
                    id=rec.id,
                    title=rec.title,
                    created_at=rec.created_at,
                    duration_seconds=rec.duration_seconds,
                    template=rec.template,
                    tags=rec.tags,
                    preview=preview_clean,
                    segment_count=len(rec.transcript),
                    has_notes=bool(rec.notes.strip()),
                    file_path=str(md_file),
                )
            )

        items.sort(key=lambda x: x.created_at, reverse=True)
        return items
