from __future__ import annotations

from backend.storage import MarkdownStorage, MeetingRecord, Sidecar, TranscriptSegment


def _meeting(segments, meeting_id="20260101-090000-aaaaaa"):
    return MeetingRecord(
        id=meeting_id,
        title="Made-up sync",
        created_at="2026-01-01T09:00:00",
        transcript=segments,
    )


def _summary(record):
    return [(s.speaker, s.source, s.lang, s.text) for s in record.transcript]


def test_src_survives_rename(tmp_path):
    storage = MarkdownStorage(tmp_path)
    saved = storage.save(
        _meeting(
            [
                TranscriptSegment(timestamp=11, source="mic", speaker="You", text="kumusta", lang="tl"),
                TranscriptSegment(timestamp=15, source="system", speaker="Speaker 1", text="hello", lang="en"),
                TranscriptSegment(timestamp=20, source="file", speaker="Audio", text="no language"),
            ]
        )
    )

    record = storage.get(saved.id)
    record.transcript[0].speaker = "Ana"
    record.title = "Renamed sync"
    storage.save(record)
    record = storage.get(saved.id)

    assert _summary(record) == [
        ("Ana", "mic", "tl", "kumusta"),
        ("Speaker 1", "system", "en", "hello"),
        ("Audio", "file", "", "no language"),
    ]
    raw = next(tmp_path.glob("*.md")).read_text(encoding="utf-8")
    assert "- **[00:00:11] Ana:** kumusta <!-- src:mic lang:tl -->" in raw
    assert "- **[00:00:20] Audio:** no language <!-- src:file -->" in raw


def test_old_transcript_lines_still_parse(tmp_path):
    (tmp_path / "old.md").write_text(
        "---\nid: old-1\ntitle: Old meeting\n---\n\n"
        "<!-- TRANSCRIPT_START -->\n## Transcript\n\n"
        "- **[00:00:11] You:** my line\n"
        "- **[01:02] System Audio:** their line <!-- a plain comment -->\n"
        "<!-- TRANSCRIPT_END -->\n",
        encoding="utf-8",
    )

    record = MarkdownStorage(tmp_path).get("old-1")

    assert _summary(record) == [
        ("You", "mic", "", "my line"),
        ("System Audio", "system", "", "their line <!-- a plain comment -->"),
    ]
    assert [s.timestamp for s in record.transcript] == [11.0, 62.0]


def test_speaker_names_cannot_break_the_line(tmp_path):
    storage = MarkdownStorage(tmp_path)
    saved = storage.save(
        _meeting(
            [TranscriptSegment(timestamp=1, source="mic", speaker="<Ana>: **the\nboss**", text="hi")]
        )
    )

    record = storage.get(saved.id)

    assert _summary(record) == [("Ana the boss", "mic", "", "hi")]


def test_sidecar_roundtrip_and_delete(tmp_path):
    sidecar = Sidecar(tmp_path, "abc")
    assert sidecar.load() == {}

    sidecar.save({"redo": {"state": "pending", "error": ""}})

    assert (tmp_path / ".echo" / "abc.json").exists()
    assert Sidecar(tmp_path, "abc").load() == {"redo": {"state": "pending", "error": ""}}
    sidecar.delete()
    assert sidecar.load() == {}


def test_sidecar_stays_inside_its_folder(tmp_path):
    sidecar = Sidecar(tmp_path, "..\\..\\escape")

    assert sidecar.path.parent == tmp_path / ".echo"
