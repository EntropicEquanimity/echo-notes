from __future__ import annotations

import wave

import numpy as np

from backend.audio_capture import AlignedWavWriter, StreamResampler, _StreamChunker

SR = 16000
PACKET = SR // 10


def _packets(audio):
    return [audio[i : i + PACKET] for i in range(0, audio.size, PACKET)]


def _noise(seconds, amplitude=0.2, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.uniform(-amplitude, amplitude, int(SR * seconds))).astype(np.float32)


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
