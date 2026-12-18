from __future__ import annotations

import wave

import numpy as np
import pytest

from backend import audio_capture
from backend.audio_capture import AlignedWavWriter, StreamResampler, _StreamChunker

SR = 16000
PACKET = SR // 10


def _packets(audio):
    return [audio[i : i + PACKET] for i in range(0, audio.size, PACKET)]


def _noise(seconds, amplitude=0.2, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.uniform(-amplitude, amplitude, int(SR * seconds))).astype(np.float32)


def _rms_noise(seconds, rms, seed=0):
    return _noise(seconds, rms * np.sqrt(3), seed)  # uniform noise has an RMS of amplitude / sqrt(3)


class _Clock:
    """The chunker judges pauses by the clock; here it runs at the speed of the audio."""

    now = 0.0

    def monotonic(self):
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(audio_capture, "time", clock)
    return clock


def _stream(chunker, audio, clock):
    """Every chunk made from audio that arrives in real time, up to and including the last."""
    chunks = []
    for i, packet in enumerate(_packets(audio)):
        clock.now = (i + 1) * 0.1
        chunks += [chunker.push_audio(packet, clock.now), chunker.tick()]
    chunks.append(chunker.flush())
    return [c for c in chunks if c is not None]


def _app_chunker(max_chunk=14.0):
    """The app's own settings for a system audio stream."""
    return _StreamChunker("system", "System Audio", 0.008, 1.1, max_chunk)


def test_writer_pads_gap(tmp_path):
    path = tmp_path / "audio" / "a.wav"
    writer = AlignedWavWriter(path)
    second = np.full(SR, 0.5, dtype=np.float32)
    writer.write(second, 1.0)
    writer.write(second, 10.0)
    writer.close()

    with wave.open(str(path), "rb") as wf:
        assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) == (1, 2, SR)
        data = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)

    assert abs(data.size / SR - 10.0) <= 0.1
    assert np.all(data[:SR] != 0)
    assert np.all(data[SR : 9 * SR] == 0)
    assert np.all(data[-SR:] != 0)


def test_resampler_is_continuous():
    t = np.arange(48000 * 2) / 48000
    pcm = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)

    whole = StreamResampler(1, 48000).push(pcm.tobytes())
    streamed = StreamResampler(1, 48000)
    pieces = np.concatenate(
        [streamed.push(pcm[i : i + 4800].tobytes()) for i in range(0, pcm.size, 4800)]
    )

    n = min(whole.size, pieces.size)
    assert n > SR * 1.9
    assert whole.dtype == np.float32
    assert np.max(np.abs(whole[:n] - pieces[:n])) < 0.01


def test_long_speech_cuts_at_quiet_point():
    chunker = _StreamChunker("system", "System Audio", 0.01, 1.1, 8.0)
    audio = _noise(9.0)
    audio[6 * SR : int(6.2 * SR)] = 0.0  # 0.2 s dip, 2 s before the limit

    chunks = []
    for i, packet in enumerate(_packets(audio)):
        chunk = chunker.push_audio(packet, (i + 1) * 0.1)
        if chunk is not None:
            chunks.append(chunk)

    assert len(chunks) == 1
    first = chunks[0]
    assert 6.0 <= first.audio.size / SR <= 6.2

    rest = chunker.flush()
    assert rest is not None
    np.testing.assert_array_equal(np.concatenate([first.audio, rest.audio]), audio)
    assert abs(rest.timestamp - (first.timestamp + first.audio.size / SR)) <= 0.01


def test_preroll_cleared_after_flush():
    chunker = _StreamChunker("mic", "You", 0.01, 0.0, 14.0)
    for i, packet in enumerate(_packets(_noise(0.5))):
        assert chunker.push_audio(packet, (i + 1) * 0.1) is None
    assert chunker.push_audio(np.zeros(PACKET, dtype=np.float32), 0.6) is not None

    second = _noise(0.5, seed=1)
    for i, packet in enumerate(_packets(second)):
        chunker.push_audio(packet, 0.7 + i * 0.1)

    chunk = chunker.flush()
    assert chunk is not None
    np.testing.assert_array_equal(chunk.audio, second)


QUIET_SPEECH = 0.004  # half the app's fixed threshold, about -48 dBFS
ROOM = 0.0004  # a quiet room, about -68 dBFS


def test_quiet_speech_is_chunked(clock):
    audio = np.concatenate([_rms_noise(3, ROOM, 1), _rms_noise(2, QUIET_SPEECH, 2), _rms_noise(4, ROOM, 3)])
    chunks = _stream(_app_chunker(), audio, clock)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert 2.5 <= chunk.timestamp <= 3.0  # starts with the speech, not the room before it
    assert 2.0 <= chunk.audio.size / SR <= 4.0  # holds all of it, and not seconds of the room after


def test_quiet_speech_after_a_loud_start_is_chunked(clock):
    audio = np.concatenate(
        [_rms_noise(2, 0.05, 1), _rms_noise(3, ROOM, 2), _rms_noise(2, QUIET_SPEECH, 3), _rms_noise(3, ROOM, 4)]
    )
    chunks = _stream(_app_chunker(), audio, clock)

    assert len(chunks) == 2
    assert 4.5 <= chunks[1].timestamp <= 5.2


@pytest.mark.parametrize(
    "rms", [0.0, 0.0001, ROOM, 0.0015, 0.004], ids=["digital silence", "-80 dB", "quiet room", "hiss", "loud hum"]
)
def test_silence_and_steady_noise_are_not_chunked(clock, rms):
    audio = _rms_noise(40, rms) if rms else np.zeros(SR * 40, dtype=np.float32)
    assert _stream(_app_chunker(), audio, clock) == []


def test_noise_after_dead_air_is_not_chunked(clock):
    audio = np.concatenate([np.zeros(SR * 5, dtype=np.float32), _rms_noise(30, 0.002)])
    assert _stream(_app_chunker(), audio, clock) == []


def test_louder_noise_does_not_lower_the_bar(clock):
    # Speech that is quiet next to a noisy room is not found, however it compares with silence
    room = 0.003
    audio = np.concatenate([_rms_noise(4, room, 1), _rms_noise(2, 0.004, 2), _rms_noise(4, room, 3)])
    assert _stream(_app_chunker(), audio, clock) == []


def test_loud_speech_is_still_chunked_whatever_the_room(clock):
    audio = np.concatenate([_rms_noise(4, 0.003, 1), _rms_noise(2, 0.05, 2), _rms_noise(4, 0.003, 3)])
    chunks = _stream(_app_chunker(), audio, clock)
    assert len(chunks) == 1
    assert chunks[0].audio.size / SR >= 2.0


def _phrases(seconds, rms, seed=0):
    """Talking: 1.2 s of speech, then a 0.4 s breath that is shorter than the chunker's pause."""
    pieces = []
    for k in range(int(seconds / 1.6)):
        pieces += [_rms_noise(1.2, rms, seed + 2 * k), _rms_noise(0.4, ROOM, seed + 2 * k + 1)]
    return np.concatenate(pieces)


def test_long_quiet_speech_is_still_cut_at_the_longest_chunk(clock):
    speech = _phrases(20, QUIET_SPEECH, seed=10)
    audio = np.concatenate([_rms_noise(3, ROOM, 1), speech, _rms_noise(4, ROOM, 3)])
    chunks = _stream(_app_chunker(max_chunk=14.0), audio, clock)

    assert len(chunks) == 2
    assert chunks[0].audio.size / SR <= 14.0
    covered = sum(c.audio.size for c in chunks) / SR
    assert speech.size / SR <= covered <= speech.size / SR + 2.0
    assert abs(chunks[1].timestamp - (chunks[0].timestamp + chunks[0].audio.size / SR)) <= 0.01


def test_steady_noise_that_starts_late_stops_being_speech(clock):
    # A fan switched on: louder than the quiet room, but not speech, so it is heard for a while only
    audio = np.concatenate([_rms_noise(5, ROOM, 1), _rms_noise(60, 0.003, 2)])
    chunks = _stream(_app_chunker(), audio, clock)

    assert sum(c.audio.size for c in chunks) / SR <= 20.0
    assert all(c.timestamp < 25.0 for c in chunks)
