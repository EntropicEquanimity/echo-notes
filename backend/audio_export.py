"""One listenable MP3 of a meeting, mixed from its saved channel recordings."""
from __future__ import annotations

import wave
from pathlib import Path

import av
import numpy as np

BLOCK_FRAMES = 16000 * 10  # ten seconds at a time, so an hour is never held in memory
BIT_RATE = 64_000


def mix_to_mp3(sources: list[Path], target: Path) -> None:
    """Add the recordings together (they are time-aligned, mono, 16-bit) and write an MP3."""
    readers = [wave.open(str(path), "rb") for path in sources]
    try:
        rate = readers[0].getframerate()
        with av.open(str(target), "w", format="mp3") as output:
            stream = output.add_stream("libmp3lame", rate=rate, layout="mono")
            stream.bit_rate = BIT_RATE
            written = 0
            while True:
                blocks = [
                    np.frombuffer(reader.readframes(BLOCK_FRAMES), dtype=np.int16)
                    for reader in readers
                ]
                length = max(len(block) for block in blocks)
                if not length:
                    break
                mixed = np.zeros(length, dtype=np.int32)
                for block in blocks:
                    mixed[: len(block)] += block
                samples = np.clip(mixed, -32768, 32767).astype(np.int16)
                frame = av.AudioFrame.from_ndarray(samples[None, :], format="s16", layout="mono")
                frame.sample_rate = rate
                frame.pts = written
                written += length
                output.mux(stream.encode(frame))
            output.mux(stream.encode(None))
    finally:
        for reader in readers:
            reader.close()
