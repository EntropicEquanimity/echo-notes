"""Dataset download and preparation. The network is replaced by bytes made here."""
from __future__ import annotations

import io
import tarfile
import urllib.error

import numpy as np
import pytest

from evals import datasets

SR = 16000
# (file name, sentence id), in archive order; 1.wav and 2.wav are two readings of one sentence
MEMBERS = [("3.wav", "30"), ("1.wav", "10"), ("2.wav", "10"), ("4.wav", "40")]


class Response(io.BytesIO):
    def __init__(self, body: bytes, length: int | None = None) -> None:
        super().__init__(body)
        self.headers = {"Content-Length": str(len(body) if length is None else length)}


def _tsv(members) -> bytes:
    rows = [
        f"{sentence}\t{name}\tSentence {sentence}.\tsentence {sentence}\ts e\t16000\tFEMALE"
        for name, sentence in sorted(members)
    ]
    return ("\n".join(rows) + "\n").encode("utf-8")


def _archive(names: list[str]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        folder = tarfile.TarInfo("test")
        folder.type = tarfile.DIRTYPE
        archive.addfile(folder)
        for name in names:
            body = f"audio of {name}".encode()
            info = tarfile.TarInfo(name if "/" in name else f"test/{name}")
            info.size = len(body)
            archive.addfile(info, io.BytesIO(body))
    return buffer.getvalue()


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://example.invalid", code, "made up", None, None)


@pytest.fixture
def waits(monkeypatch):
    seconds: list[float] = []
    monkeypatch.setattr(datasets.time, "sleep", seconds.append)
    return seconds


def _serve(monkeypatch, members=MEMBERS, archives=None) -> list[str]:
    opened: list[str] = []
    bodies = list(archives or [_archive([name for name, _ in members])])

    def _open(url):
        opened.append(url)
        if url.endswith(".tsv"):
            return Response(_tsv(members))
        return Response(bodies.pop(0) if len(bodies) > 1 else bodies[0])

    monkeypatch.setattr(datasets, "_open", _open)
    return opened


def _offline(monkeypatch):
    def _open(url):
        raise AssertionError(f"opened {url}")

    monkeypatch.setattr(datasets, "_open", _open)


def test_clips_come_in_archive_order_one_per_sentence(tmp_path, monkeypatch):
    opened = _serve(monkeypatch)

    clips = datasets.fleurs("en", 3, tmp_path)

    assert [(c.id, c.path.name) for c in clips] == [("30", "3.wav"), ("10", "1.wav"), ("40", "4.wav")]
    assert clips[0].text == "Sentence 30."
    assert clips[0].path.read_bytes() == b"audio of 3.wav"
    assert clips[0].path.parent == tmp_path / "fleurs" / "en_us"
    assert not (tmp_path / "fleurs" / "en_us" / "2.wav").exists()
    assert all("/en_us/" in url for url in opened)


def test_a_smaller_run_reuses_what_was_taken(tmp_path, monkeypatch):
    _serve(monkeypatch)
    first = datasets.fleurs("en", 3, tmp_path)
    _offline(monkeypatch)

    assert datasets.fleurs("en", 2, tmp_path) == first[:2]


def test_an_archive_name_cannot_leave_the_data_folder(tmp_path, monkeypatch):
    data = tmp_path / "a" / "b" / "data"
    _serve(monkeypatch, [("evil.wav", "1")], [_archive(["test/../../evil.wav"])])

    [clip] = datasets.fleurs("en", 1, data)

    assert clip.path == data / "fleurs" / "en_us" / "evil.wav"
    assert [p for p in tmp_path.rglob("evil.wav")] == [clip.path]


def test_a_cut_off_archive_is_fetched_again(tmp_path, monkeypatch, waits):
    whole = _archive([name for name, _ in MEMBERS])
    _serve(monkeypatch, archives=[whole[: len(whole) // 3], whole])

    clips = datasets.fleurs("en", 3, tmp_path)

    assert [c.id for c in clips] == ["30", "10", "40"]
    assert waits == [2]


def test_read_rttm():
    text = (
        "SPEAKER ES2004a 1 1.5 2.0 <NA> <NA> FEE013 <NA> <NA>\n"
        "SPEAKER ES2004a 1 3.0 0.5 <NA> <NA> MEE014 <NA> <NA>\n"
    )

    assert datasets.read_rttm(text) == [(1.5, 3.5, "FEE013"), (3.0, 3.5, "MEE014")]


def test_a_meeting_is_its_audio_and_its_speaker_times(tmp_path, monkeypatch):
    rttm = b"SPEAKER ES2004a 1 0.0 1.0 <NA> <NA> FEE013 <NA> <NA>\n"
    monkeypatch.setattr(
        datasets, "_open", lambda url: Response(rttm if url.endswith(".rttm") else b"sound")
    )

    path, segments = datasets.ami("ES2004a", tmp_path)

    assert path == tmp_path / "ami" / "ES2004a.Mix-Headset.wav"
    assert path.read_bytes() == b"sound"
    assert segments == [(0.0, 1.0, "FEE013")]


def test_written_audio_reads_back(tmp_path):
    audio = np.linspace(-0.5, 0.5, SR, dtype=np.float32)
    path = tmp_path / "work" / "a.wav"

    datasets.write_wav(path, audio)

    assert datasets.read_audio(path) == pytest.approx(audio, abs=1e-3)


def test_join_puts_silence_between_only():
    one = np.ones(SR, dtype=np.float32)

    joined = datasets.join([one, one], 0.5)

    assert len(joined) == 40000
    assert joined[0] == 1 and joined[-1] == 1 and joined[SR + 100] == 0


def test_trim_silence_keeps_a_little_at_the_edges():
    tone = np.full(SR, 0.1, dtype=np.float32)
    audio = np.concatenate([np.zeros(SR, dtype=np.float32), tone])

    trimmed = datasets.trim_silence(audio)

    assert len(trimmed) == SR + int(0.05 * SR)
    assert not trimmed[: int(0.05 * SR)].any()


def test_trim_silence_leaves_a_clip_with_nothing_loud_enough():
    quiet = np.full(SR, 0.001, dtype=np.float32)

    assert len(datasets.trim_silence(quiet)) == SR


def test_download_retries_after_503(tmp_path, monkeypatch, waits):
    answers = [_http_error(503), _http_error(503), Response(b"whole")]

    def _open(url):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(datasets, "_open", _open)

    path = datasets.download("https://example.invalid/a", tmp_path / "a.bin")

    assert path.read_bytes() == b"whole"
    assert waits == [2, 4]
    assert list(tmp_path.iterdir()) == [path]


def _always(answer):
    def _open(url):
        if isinstance(answer, Exception):
            raise answer
        return Response(*answer)

    return _open


@pytest.mark.parametrize(
    "answer", [_http_error(503), (b"half", 100)], ids=["server-error", "short-body"]
)
def test_a_failed_download_leaves_nothing(tmp_path, monkeypatch, waits, answer):
    monkeypatch.setattr(datasets, "_open", _always(answer))

    with pytest.raises(OSError):
        datasets.download("https://example.invalid/a", tmp_path / "a.bin", attempts=3)

    assert list(tmp_path.iterdir()) == []
    assert len(waits) == 2


def test_the_wait_between_attempts_stops_growing(tmp_path, monkeypatch, waits):
    monkeypatch.setattr(datasets, "_open", _always(_http_error(503)))

    with pytest.raises(urllib.error.HTTPError):
        datasets.download("https://example.invalid/a", tmp_path / "a.bin", attempts=9)

    assert waits == [2, 4, 8, 16, 32, 60, 60, 60]


def test_a_missing_file_is_not_retried(tmp_path, monkeypatch, waits):
    monkeypatch.setattr(datasets, "_open", _always(_http_error(404)))

    with pytest.raises(urllib.error.HTTPError):
        datasets.download("https://example.invalid/a", tmp_path / "a.bin")

    assert waits == []


def test_an_existing_download_is_kept(tmp_path, monkeypatch):
    (tmp_path / "a.bin").write_bytes(b"old")
    _offline(monkeypatch)

    assert datasets.download("https://example.invalid/a", tmp_path / "a.bin").read_bytes() == b"old"


def test_level_brings_quiet_and_loud_speech_to_the_same_loudness():
    tone = np.sin(np.linspace(0, 2000, 16000)).astype(np.float32)
    silence = np.zeros(16000, dtype=np.float32)
    for amplitude in (0.004, 0.5):
        out = datasets.level(np.concatenate([tone * amplitude, silence]))
        assert np.sqrt(np.mean(out[:16000] ** 2)) == pytest.approx(0.05, rel=0.05)
        assert not out[16000:].any()


def test_level_never_clips_and_leaves_silence_alone():
    spike = np.full(16000, 0.001, dtype=np.float32)
    spike[0] = 0.5
    assert np.abs(datasets.level(spike)).max() <= 0.99 + 1e-6
    assert not datasets.level(np.zeros(16000, dtype=np.float32)).any()
