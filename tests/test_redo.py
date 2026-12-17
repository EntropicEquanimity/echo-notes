"""The accurate pass, speaker naming and the endpoints around them. Everything heavy is faked."""
from __future__ import annotations

import importlib
import json
import threading
import time
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend import config
from backend.audio_export import mix_to_mp3
from backend.config import AppSettings
from backend.llm import Engine
from backend.redo import RedoQueue, audio_path, run_redo
from backend.speakers import Turn, VoiceStore, fit_to_count
from backend.storage import MarkdownStorage, MeetingRecord, Sidecar, TranscriptSegment
from backend.transcriber import WhisperTranscriber

SR = 16000
ANA = [1.0, 0.0, 0.0, 0.0]
BEN = [0.0, 1.0, 0.0, 0.0]


class FakeTranscriber:
    """Decodes the made-up WAVs for real, but never loads a model."""

    def __init__(self, text="redone text"):
        self.text = text
        self.calls: list[dict] = []
        self.on_block = None
        self.unloads = 0

    _decode_audio_file_16k = staticmethod(WhisperTranscriber._decode_audio_file_16k)

    def _speech_blocks(self, audio):
        return [(0, len(audio))] if np.any(audio) else []

    def transcribe_block(self, audio, **kwargs):
        self.calls.append({"samples": len(audio), **kwargs})
        if self.on_block:
            self.on_block()
        return self.text, "en" if self.text else ""

    def ensure_loaded(self, *args, **kwargs):
        pass

    def unload(self):
        self.unloads += 1

    status = {"loaded": False, "loading": False, "cuda_available": False}


class FakeSpeakers:
    """One two-second turn per channel; the voice depends on how loud the channel is."""

    def __init__(self, installed=True, turns=None):
        self.installed = installed
        self.turns = turns

    def available(self):
        return self.installed

    def diarize(self, audio, on_progress=None):
        if on_progress:
            on_progress(0.5)
        if self.turns is not None:
            return list(self.turns)
        return [Turn(start=1.0, end=3.0, cluster=0)] if np.any(audio) else []

    def embed(self, audio):
        if len(audio) < SR // 2:  # too short, as SherpaSpeakers has it
            return []
        return ANA if np.abs(audio).max() < 0.2 else BEN


def _write_audio(notes_dir, meeting_id, channel, level=0.1, seconds=4.0):
    path = audio_path(notes_dir, meeting_id, channel)
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.full(int(SR * seconds), int(level * 32767), dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(samples.tobytes())
    return path


def _meeting(storage, meeting_id="m1", channels=("system",), text="rough text"):
    speakers = {"system": "System Audio", "mic": "You"}
    return storage.save(
        MeetingRecord(
            id=meeting_id,
            title="Made-up sync",
            created_at="2026-01-01T09:00:00",
            transcript=[
                TranscriptSegment(timestamp=1, source=c, speaker=speakers[c], text=text)
                for c in channels
            ],
        )
    )


@pytest.fixture
def storage(tmp_path):
    return MarkdownStorage(tmp_path / "notes")


def _run(storage, meeting_id, transcriber, speakers=None, **settings):
    stages: list[tuple[str, float]] = []
    run_redo(
        meeting_id,
        storage,
        transcriber,
        speakers or FakeSpeakers(),
        VoiceStore(storage.notes_dir / "speakers.json"),
        AppSettings(notes_dir=str(storage.notes_dir), **settings),
        lambda stage, progress: stages.append((stage, progress)),
    )
    return stages


def _state(storage, meeting_id="m1"):
    return Sidecar(storage.notes_dir, meeting_id).load().get("redo", {}).get("state")


def _lines(storage, meeting_id="m1"):
    return [(s.speaker, s.source, s.text) for s in storage.get(meeting_id).transcript]


# --- run_redo ---


def test_redo_replaces_rough_text_and_deletes_audio(storage):
    _meeting(storage)
    path = _write_audio(storage.notes_dir, "m1", "system")
    transcriber = FakeTranscriber()

    stages = _run(storage, "m1", transcriber, save_audio=False)

    record = storage.get("m1")
    assert _lines(storage) == [("Speaker 1", "system", "redone text")]
    assert record.transcript[0].timestamp == 1.0
    assert record.transcript[0].lang == "en"
    assert record.audio_file is None
    assert not path.exists()
    assert _state(storage) == "done"
    assert stages[-1] == ("done", 1.0)
    assert Sidecar(storage.notes_dir, "m1").load()["voices"]["Speaker 1"] == pytest.approx(ANA)
    call = transcriber.calls[0]
    assert call["accurate"] is True
    assert call["samples"] == int(2.4 * SR)  # a 2 s turn padded by 0.2 s each side


def test_keep_audio_setting_keeps_the_recording(storage):
    _meeting(storage)
    path = _write_audio(storage.notes_dir, "m1", "system")

    _run(storage, "m1", FakeTranscriber(), save_audio=True)

    assert path.exists()


def test_redo_keeps_title_and_notes_edited_meanwhile(storage):
    _meeting(storage)
    _write_audio(storage.notes_dir, "m1", "system")
    transcriber = FakeTranscriber()

    def _edit():
        record = storage.get("m1")
        record.title = "Edited meanwhile"
        record.notes = "My own notes"
        storage.save(record)

    transcriber.on_block = _edit

    _run(storage, "m1", transcriber)

    record = storage.get("m1")
    assert (record.title, record.notes) == ("Edited meanwhile", "My own notes")
    assert _lines(storage) == [("Speaker 1", "system", "redone text")]
    assert len(list(storage.notes_dir.glob("*.md"))) == 1


def test_redo_on_deleted_meeting_writes_nothing(storage):
    _meeting(storage)
    _write_audio(storage.notes_dir, "m1", "system")
    transcriber = FakeTranscriber()

    def _delete():
        storage.delete("m1")
        Sidecar(storage.notes_dir, "m1").delete()

    transcriber.on_block = _delete

    _run(storage, "m1", transcriber)

    assert list(storage.notes_dir.glob("*.md")) == []
    assert not Sidecar(storage.notes_dir, "m1").path.exists()


@pytest.mark.parametrize("level", [0.0, 0.1], ids=["silent", "nothing-recognised"])
def test_empty_result_keeps_rough_text(storage, level):
    _meeting(storage)
    path = _write_audio(storage.notes_dir, "m1", "system", level=level, seconds=1.0)

    _run(storage, "m1", FakeTranscriber(text=""))

    assert _lines(storage) == [("System Audio", "system", "rough text")]
    assert _state(storage) == "done"
    assert path.exists()  # the recording is the only other copy of what was said


def test_channel_with_no_new_text_keeps_its_rough_lines(storage):
    _meeting(storage, channels=("system", "mic"))
    _write_audio(storage.notes_dir, "m1", "system")
    _write_audio(storage.notes_dir, "m1", "mic", level=0.0)

    _run(storage, "m1", FakeTranscriber())

    assert sorted(_lines(storage)) == [
        ("Speaker 1", "system", "redone text"),
        ("You", "mic", "rough text"),
    ]
    assert audio_path(storage.notes_dir, "m1", "mic").exists()


def test_failed_redo_keeps_audio(storage):
    _meeting(storage)
    path = _write_audio(storage.notes_dir, "m1", "system")
    transcriber = FakeTranscriber()

    def _boom():
        raise RuntimeError("made-up failure")

    transcriber.on_block = _boom

    stages = _run(storage, "m1", transcriber)

    assert path.exists()
    assert _lines(storage) == [("System Audio", "system", "rough text")]
    redo = Sidecar(storage.notes_dir, "m1").load()["redo"]
    assert redo == {"state": "failed", "error": "made-up failure"}
    assert stages[-1][0] == "failed"


def test_redo_without_audio_fails_and_keeps_text(storage):
    _meeting(storage)

    _run(storage, "m1", FakeTranscriber())

    assert _state(storage) == "failed"
    assert _lines(storage) == [("System Audio", "system", "rough text")]


@pytest.mark.parametrize(
    "speakers", [FakeSpeakers(installed=False), FakeSpeakers(turns=[])], ids=["no-models", "no-turns"]
)
def test_falls_back_to_speech_blocks(storage, speakers):
    _meeting(storage)
    _write_audio(storage.notes_dir, "m1", "system")

    _run(storage, "m1", FakeTranscriber(), speakers)

    assert _lines(storage) == [("System Audio", "system", "redone text")]


def test_numbering_continues_across_channels(storage):
    _meeting(storage, channels=("system", "mic"))
    _write_audio(storage.notes_dir, "m1", "system")
    _write_audio(storage.notes_dir, "m1", "mic", level=0.3)
    two_voices = [Turn(1.0, 3.0, 0), Turn(3.0, 4.0, 1)]

    _run(storage, "m1", FakeTranscriber(), FakeSpeakers(turns=two_voices))

    names = [s.speaker for s in storage.get("m1").transcript]
    assert sorted(names) == ["Speaker 1", "Speaker 2", "Speaker 3", "Speaker 4"]
    stamps = [s.timestamp for s in storage.get("m1").transcript]
    assert stamps == sorted(stamps)


def test_prompt_is_previous_text_of_the_same_channel(storage):
    _meeting(storage, channels=("system", "mic"))
    _write_audio(storage.notes_dir, "m1", "system", seconds=8.0)
    _write_audio(storage.notes_dir, "m1", "mic", level=0.3, seconds=8.0)
    turns = [Turn(1.0, 3.0, 0), Turn(5.0, 7.0, 0)]
    transcriber = FakeTranscriber(text="word " * 100)

    _run(storage, "m1", transcriber, FakeSpeakers(turns=turns))

    prompts = [c["prompt"] for c in transcriber.calls]
    assert prompts[0] == "" and prompts[2] == ""  # nothing carries over between channels
    assert 0 < len(prompts[1]) <= 200 and prompts[1] == prompts[3]


def test_very_long_turn_is_split_at_pauses(storage, monkeypatch):
    _meeting(storage)
    _write_audio(storage.notes_dir, "m1", "system", seconds=40.0)
    transcriber = FakeTranscriber()
    monkeypatch.setattr(transcriber, "_speech_blocks", lambda a: [(0, 10 * SR), (20 * SR, 30 * SR)])

    _run(storage, "m1", transcriber, FakeSpeakers(turns=[Turn(2.0, 40.0, 0)]))

    assert [s.timestamp for s in storage.get("m1").transcript] == [2.0, 22.0]


# --- the queue ---


def _queue(storage, transcriber, notices, idle=None):
    store = VoiceStore(storage.notes_dir / "speakers.json")
    return RedoQueue(
        storage=storage,
        transcriber=transcriber,
        speakers=FakeSpeakers(),
        get_store=lambda: store,
        get_settings=lambda: AppSettings(notes_dir=str(storage.notes_dir)),
        notify=lambda meeting_id, stage, progress: notices.append((meeting_id, stage)),
        on_idle=idle,
    )


def test_pending_redo_resumes(storage):
    for meeting_id, state in (("m1", "pending"), ("m2", "failed"), ("m3", "done")):
        _meeting(storage, meeting_id)
        _write_audio(storage.notes_dir, meeting_id, "system")
        Sidecar(storage.notes_dir, meeting_id).save({"redo": {"state": state, "error": ""}})
    notices: list = []
    queue = _queue(storage, FakeTranscriber(), notices)

    assert queue.resume_pending() == ["m1"]
    assert queue.wait_idle(10)

    assert _state(storage, "m1") == "done"
    assert _state(storage, "m2") == "failed"
    assert ("m1", "done") in notices
    assert {m for m, _ in notices} == {"m1"}


def test_queue_is_idle_before_done_is_announced(storage):
    _meeting(storage)
    _write_audio(storage.notes_dir, "m1", "system")
    seen: list = []
    queue = None
    queue = RedoQueue(
        storage=storage,
        transcriber=FakeTranscriber(),
        speakers=FakeSpeakers(),
        get_store=lambda: VoiceStore(storage.notes_dir / "speakers.json"),
        get_settings=lambda: AppSettings(notes_dir=str(storage.notes_dir)),
        notify=lambda m, stage, p: stage == "done" and seen.append(("done", queue.is_idle())),
        on_idle=lambda: seen.append(("idle", queue.is_idle())),
    )

    queue.add("m1")
    assert queue.wait_idle(10)

    assert seen == [("idle", True), ("done", True)]


# --- endpoints ---


@pytest.fixture
def api(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CONFIG_PATH", tmp_path / "config.json")
    monkeypatch.setattr(config, "DEFAULT_NOTES_DIR", tmp_path / "notes")
    main = importlib.import_module("backend.main")
    state = main.AppState(transcriber=FakeTranscriber(), speakers=FakeSpeakers())
    monkeypatch.setattr(main, "state", state)
    # not entered, so no startup work runs
    client = TestClient(main.app, base_url="http://127.0.0.1:8765")
    client.state = state
    client.main = main
    yield client
    assert state.redo.wait_idle(10)


def _redone(api, meeting_id="m1", level=0.1):
    storage = api.state.storage
    _meeting(storage, meeting_id)
    _write_audio(storage.notes_dir, meeting_id, "system", level=level)
    assert api.post(f"/api/meetings/{meeting_id}/redo").status_code == 200
    assert api.state.redo.wait_idle(10)


def _name(api, label, name, meeting_id="m1", is_me=False):
    return api.post(
        f"/api/meetings/{meeting_id}/speakers",
        json={"label": label, "name": name, "is_me": is_me},
    )


def test_naming_a_label_teaches_voice(api):
    _redone(api)

    response = _name(api, "Speaker 1", "Ana")

    assert response.status_code == 200
    assert [s["speaker"] for s in response.json()["transcript"]] == ["Ana"]
    assert response.json()["transcript"][0]["source"] == "system"
    [person] = api.get("/api/speakers").json()
    assert (person["name"], person["samples"], person["is_me"]) == ("Ana", 1, False)

    _redone(api, "m2")

    assert [s["speaker"] for s in api.get("/api/meetings/m2").json()["transcript"]] == ["Ana"]


def test_correcting_a_typo_leaves_no_second_person(api):
    _redone(api)
    _name(api, "Speaker 1", "Anna")

    _name(api, "Anna", "Ana")

    assert [p["name"] for p in api.get("/api/speakers").json()] == ["Ana"]


def test_naming_without_a_stored_voice_only_renames(api):
    _meeting(api.state.storage)

    response = _name(api, "System Audio", "Ana")

    assert [s["speaker"] for s in response.json()["transcript"]] == ["Ana"]
    assert api.get("/api/speakers").json() == []


def test_this_is_me(api):
    _redone(api)

    response = _name(api, "Speaker 1", "", is_me=True)

    assert [s["speaker"] for s in response.json()["transcript"]] == ["You"]
    assert api.get("/api/speakers").json()[0]["is_me"] is True


def test_naming_is_refused_while_the_redo_is_pending(api):
    _meeting(api.state.storage)
    Sidecar(api.state.storage.notes_dir, "m1").save({"redo": {"state": "pending", "error": ""}})

    assert _name(api, "System Audio", "Ana").status_code == 409


def test_suggestion_is_offered_then_accepted(api):
    store = api.state.voice_store()
    store.remember("Ana", [0.5, 0.0, 0.866, 0.0])  # cosine 0.5 with the fake voice

    _redone(api)

    meeting = api.get("/api/meetings/m1").json()
    assert meeting["suggestions"] == {"Speaker 1": "Ana"}
    accepted = _name(api, "Speaker 1", "Ana").json()
    assert accepted["suggestions"] == {}
    assert api.get("/api/speakers").json()[0]["samples"] == 2


def test_rename_and_forget_speaker(api):
    api.state.voice_store().remember("Ana", ANA)
    api.state.voice_store().remember("Ben", BEN)
    ana, ben = api.get("/api/speakers").json()

    assert api.put(f"/api/speakers/{ana['id']}", json={"name": "<Ana: B>"}).status_code == 200
    assert api.put(f"/api/speakers/{ana['id']}", json={"name": "ben"}).status_code == 409
    assert api.put(f"/api/speakers/{ana['id']}", json={"name": "  "}).status_code == 400
    assert api.delete(f"/api/speakers/{ben['id']}").status_code == 200
    assert api.delete(f"/api/speakers/{ben['id']}").status_code == 404
    assert [p["name"] for p in api.get("/api/speakers").json()] == ["Ana B"]


def test_delete_removes_audio_and_sidecar(api):
    storage = api.state.storage
    _meeting(storage)
    path = _write_audio(storage.notes_dir, "m1", "system")
    Sidecar(storage.notes_dir, "m1").save({"redo": {"state": "failed", "error": "x"}})

    assert api.delete("/api/meetings/m1").status_code == 200

    assert not path.exists()
    assert not Sidecar(storage.notes_dir, "m1").path.exists()


def test_redo_needs_audio(api):
    _meeting(api.state.storage)

    assert api.post("/api/meetings/m1/redo").status_code == 400
    assert api.post("/api/meetings/nope/redo").status_code == 404


def test_model_is_unloaded_only_when_idle(api):
    transcriber = api.state.transcriber
    release = threading.Event()
    transcriber.on_block = lambda: release.wait(10)
    _meeting(api.state.storage)
    _write_audio(api.state.storage.notes_dir, "m1", "system")
    api.post("/api/meetings/m1/redo")

    api.state.release_transcriber()
    assert transcriber.unloads == 0

    release.set()
    assert api.state.redo.wait_idle(10)
    assert transcriber.unloads == 1


def test_notes_folder_cannot_change_while_the_redo_runs(api, tmp_path):
    release = threading.Event()
    api.state.transcriber.on_block = lambda: release.wait(10)
    _meeting(api.state.storage)
    _write_audio(api.state.storage.notes_dir, "m1", "system")
    api.post("/api/meetings/m1/redo")
    moved = {**api.get("/api/settings").json(), "notes_dir": str(tmp_path / "elsewhere")}

    assert api.put("/api/settings", json=moved).status_code == 409

    release.set()
    assert api.state.redo.wait_idle(10)
    assert api.put("/api/settings", json=moved).status_code == 200


def test_summary_does_not_undo_a_redo_that_finished_meanwhile(api, monkeypatch):
    _meeting(api.state.storage)

    class SlowEngine(Engine):
        id = label = "fake"

        def available(self):
            return True

        async def stream(self, system, prompt):
            record = api.state.storage.get("m1")
            record.transcript[0].text = "redone text"
            api.state.storage.save(record)
            yield "made-up notes"

    monkeypatch.setattr(api.state, "engine", SlowEngine)

    response = api.post("/api/meetings/m1/summarize", json={})

    assert '"type": "done"' in response.text
    record = api.state.storage.get("m1")
    assert record.notes == "made-up notes"
    assert record.transcript[0].text == "redone text"


def _wav_bytes(tmp_path, seconds=4.0):
    path = _write_audio(tmp_path, "upload", "file", seconds=seconds)
    return path.read_bytes()


def test_import_audio_returns_before_the_redo(api, tmp_path):
    api.state.settings.save_audio = False
    release = threading.Event()
    api.state.transcriber.on_block = lambda: release.wait(10)

    response = api.post(
        "/api/meetings/import-audio",
        files={"file": ("team_call.wav", _wav_bytes(tmp_path), "audio/wav")},
    )

    assert response.status_code == 200
    meeting = response.json()
    assert meeting["title"] == "team call"
    assert meeting["transcript"] == []
    assert meeting["redo"]["state"] == "pending"
    saved = audio_path(api.state.storage.notes_dir, meeting["id"], "file")
    with wave.open(str(saved), "rb") as wf:
        assert (wf.getnchannels(), wf.getframerate(), wf.getnframes()) == (1, SR, 4 * SR)

    release.set()
    assert api.state.redo.wait_idle(10)
    [line] = api.state.storage.get(meeting["id"]).transcript
    assert (line.source, line.text) == ("file", "redone text")
    assert not saved.exists()


def test_import_of_an_unreadable_file_is_rejected(api):
    response = api.post(
        "/api/meetings/import-audio", files={"file": ("x.wav", b"not audio", "audio/wav")}
    )

    assert response.status_code == 400
    assert api.get("/api/meetings").json() == []


# --- recording ---


class FakeCapture:
    """Stands in for the audio devices: records two made-up channels and one chunk."""

    instances: list = []

    def __init__(self, on_chunk, audio_paths, **kwargs):
        self.on_chunk = on_chunk
        self.audio_paths = audio_paths
        self.active_sources = ["system"]
        self.warnings: list[str] = []
        self.is_paused = False
        self.elapsed_seconds = 4.0
        FakeCapture.instances.append(self)

    def start(self):
        pass

    def stop(self):
        meeting_id = self.audio_paths["system"].name.removesuffix("-system.wav")
        _write_audio(self.audio_paths["system"].parent.parent, meeting_id, "system")
        self.on_chunk(
            self.chunk_type("system", "System Audio", 1.0, np.zeros(SR, dtype=np.float32))
        )
        return 4.0


@pytest.fixture
def recorder(api, monkeypatch):
    FakeCapture.instances = []
    FakeCapture.chunk_type = api.main.AudioChunk
    monkeypatch.setattr(api.main, "DualAudioCapture", FakeCapture)
    return api


def test_recording_always_saves_audio(recorder):
    recorder.state.settings.save_audio = False  # still recorded: the redo needs it

    meeting = recorder.post("/api/recording/start", json={}).json()["meeting"]

    paths = FakeCapture.instances[0].audio_paths
    assert set(paths) == {"system", "mic"}
    assert paths["system"] == audio_path(recorder.state.storage.notes_dir, meeting["id"], "system")
    recorder.post("/api/recording/stop")


def test_stop_saves_rough_text_then_redoes(recorder):
    release = threading.Event()
    transcriber = recorder.state.transcriber
    transcriber.on_block = lambda: transcriber.calls[-1].get("accurate") and release.wait(10)
    recorder.post("/api/recording/start", json={})

    meeting = recorder.post("/api/recording/stop").json()

    assert [s["text"] for s in meeting["transcript"]] == ["redone text"]
    assert meeting["transcript"][0]["speaker"] == "System Audio"
    assert meeting["redo"]["state"] == "pending"

    # A second recording can run while the first is still being redone
    second = recorder.post("/api/recording/start", json={})
    assert second.status_code == 200

    release.set()
    assert recorder.state.redo.wait_idle(10)
    assert recorder.state.storage.get(meeting["id"]).transcript[0].speaker == "Speaker 1"
    assert recorder.get("/api/recording/status").json()["recording"] is True
    recorder.post("/api/recording/stop")


def test_stop_does_not_wait_for_slow_live_transcription(recorder, monkeypatch):
    monkeypatch.setattr(recorder.main, "STOP_WAIT_SECONDS", 0.05)
    release = threading.Event()
    recorder.state.transcriber.on_block = lambda: release.wait(10)
    recorder.post("/api/recording/start", json={})

    started = time.monotonic()
    meeting = recorder.post("/api/recording/stop").json()

    assert time.monotonic() - started < 5
    assert meeting["transcript"] == []
    assert meeting["redo"]["state"] == "pending"
    recorder.state.release_transcriber()
    assert recorder.state.transcriber.unloads == 0  # the last chunk still needs the model

    # A new recording must not receive the old meeting's late line
    recorder.post("/api/recording/start", json={})
    release.set()
    assert recorder.state.wait_finalized(10)
    assert recorder.state.redo.wait_idle(10)
    assert recorder.state.current_meeting.transcript == []
    assert [s.text for s in recorder.state.storage.get(meeting["id"]).transcript] == ["redone text"]
    recorder.post("/api/recording/stop")


def test_quit_while_recording_saves_and_leaves_the_redo_pending(recorder, monkeypatch):
    monkeypatch.setattr(recorder.main, "_exit_soon", lambda: None)
    meeting = recorder.post("/api/recording/start", json={}).json()["meeting"]

    recorder.post("/api/system/shutdown")

    assert recorder.state.storage.get(meeting["id"]) is not None
    assert _state(recorder.state.storage, meeting["id"]) == "pending"
    sidecar = json.loads(
        Sidecar(recorder.state.storage.notes_dir, meeting["id"]).path.read_text(encoding="utf-8")
    )
    assert sidecar["redo"]["state"] == "pending"
    assert recorder.state.redo.is_idle()


# --- progress and saved audio ---


def test_progress_moves_while_speakers_are_told_apart(storage):
    _meeting(storage, channels=("system", "mic"))
    _write_audio(storage.notes_dir, "m1", "system")
    _write_audio(storage.notes_dir, "m1", "mic", level=0.5)

    stages = _run(storage, "m1", FakeTranscriber())

    speakers = [value for stage, value in stages if stage == "speakers"]
    assert speakers == pytest.approx([0.0, 0.125, 0.25, 0.375])
    values = [value for _, value in stages]
    assert values == sorted(values)


def test_audio_is_kept_unless_the_owner_says_otherwise(storage):
    _meeting(storage)
    path = _write_audio(storage.notes_dir, "m1", "system")

    _run(storage, "m1", FakeTranscriber())

    assert AppSettings().save_audio is True
    assert path.exists()


def test_mix_holds_both_sides_at_their_full_length(tmp_path):
    system = _write_audio(tmp_path, "m1", "system", level=0.2, seconds=12.0)
    mic = _write_audio(tmp_path, "m1", "mic", level=0.3, seconds=3.0)
    target = tmp_path / "call.mp3"

    mix_to_mp3([system, mic], target)

    audio, _ = WhisperTranscriber._decode_audio_file_16k(str(target))
    assert len(audio) / SR == pytest.approx(12.0, abs=0.2)
    assert audio[SR : 2 * SR].mean() == pytest.approx(0.5, abs=0.05)  # both at once
    assert audio[6 * SR : 7 * SR].mean() == pytest.approx(0.2, abs=0.05)  # one has ended


# --- the owner says how many people there were ---


def _loud(*levels):
    """Audio whose loudness says who is talking, and the turns that go with it."""
    audio = np.concatenate([np.full(int(SR * secs), lvl, dtype=np.float32) for lvl, secs in levels])
    turns, at = [], 0.0
    for cluster, (_, secs) in enumerate(levels):
        turns.append(Turn(start=at, end=at + secs, cluster=cluster))
        at += secs
    return audio, turns


def _embed(audio):
    """Quiet voices sound like Ana, loud ones like Ben, the very loud one like neither."""
    peak = np.abs(audio).max()
    return ANA if peak < 0.2 else BEN if peak < 0.7 else [0.0, 0.0, 1.0, 0.0]


def test_a_stray_noise_does_not_take_one_of_the_places():
    # Ana twice, Ben once, and a short noise unlike either
    audio, turns = _loud((0.1, 30), (0.5, 30), (0.15, 20), (0.9, 2))

    fitted = fit_to_count(audio, turns, _embed, 2)

    ana, ben, ana_again, noise = [t.cluster for t in fitted]
    assert ana == ana_again != ben
    assert noise in (ana, ben)
    assert [(t.start, t.end) for t in fitted] == [(t.start, t.end) for t in turns]


def test_a_voice_too_brief_to_compare_goes_with_its_neighbour():
    audio, turns = _loud((0.1, 30), (0.5, 30), (0.15, 20), (0.5, 1))

    fitted = fit_to_count(audio, turns, _embed, 2)

    assert fitted[3].cluster == fitted[2].cluster


def test_fewer_voices_than_the_count_are_left_alone():
    audio, turns = _loud((0.1, 30), (0.5, 30))

    assert fit_to_count(audio, turns, _embed, 5) == turns


def test_one_person_at_the_microphone_skips_telling_apart(storage):
    _meeting(storage, channels=("mic",))
    _write_audio(storage.notes_dir, "m1", "mic")
    sidecar = Sidecar(storage.notes_dir, "m1")
    sidecar.save({"people": {"mic": 1}})

    class NoDiarizing(FakeSpeakers):
        def diarize(self, audio, on_progress=None):
            raise AssertionError("should not be asked")

    _run(storage, "m1", FakeTranscriber(), NoDiarizing())

    assert _lines(storage) == [("You", "mic", "redone text")]
    assert sidecar.load()["people"] == {"mic": 1}


def test_redo_endpoint_remembers_the_counts(api):
    _meeting(api.state.storage)
    _write_audio(api.state.storage.notes_dir, "m1", "system")

    assert api.post("/api/meetings/m1/redo", json={"others": 0}).status_code == 422
    response = api.post("/api/meetings/m1/redo", json={"others": 2, "at_mic": 1})

    assert response.status_code == 200
    assert response.json()["people"] == {"system": 2, "file": 2, "mic": 1}
    assert api.state.redo.wait_idle(10)
    assert api.get("/api/meetings/m1").json()["people"]["system"] == 2
