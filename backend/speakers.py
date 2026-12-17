from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

CLUSTER_THRESHOLD = 0.5
MAJOR_SECONDS = 10.0  # with a known head count, a voice heard less than this joins another
MIN_AUDIO_DURATION = 0.5
SAMPLE_RATE = 16000
# The library's default is one thread. Past four, little is gained.
MODEL_THREADS = max(1, min(4, (os.cpu_count() or 2) // 2))


class Interrupted(Exception):
    """The app is closing: leave the work to be resumed at the next launch."""


@dataclass
class Turn:
    start: float
    end: float
    cluster: int


@dataclass
class Label:
    name: str
    suggestion: str | None = None


class SherpaSpeakers:
    def __init__(self, models_dir: Path) -> None:
        self._models_dir = Path(models_dir)
        self._seg_path = (
            self._models_dir
            / "sherpa-onnx-pyannote-segmentation-3-0"
            / "model.onnx"
        )
        self._emb_path = (
            self._models_dir
            / "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
        )
        self._diarizer = None
        self._embedder = None

    def available(self) -> bool:
        return self._seg_path.exists() and self._emb_path.exists()

    def _ensure_diarizer(self):
        if self._diarizer is None:
            import sherpa_onnx

            cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
                segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
                    pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(
                        model=str(self._seg_path)
                    ),
                    num_threads=MODEL_THREADS,
                ),
                embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(self._emb_path), num_threads=MODEL_THREADS
                ),
                clustering=sherpa_onnx.FastClusteringConfig(
                    num_clusters=-1, threshold=CLUSTER_THRESHOLD
                ),
                min_duration_on=0.3,
                min_duration_off=0.5,
            )
            self._diarizer = sherpa_onnx.OfflineSpeakerDiarization(cfg)
        return self._diarizer

    def _ensure_embedder(self):
        if self._embedder is None:
            import sherpa_onnx

            self._embedder = sherpa_onnx.SpeakerEmbeddingExtractor(
                sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                    model=str(self._emb_path), num_threads=MODEL_THREADS
                )
            )
        return self._embedder

    def diarize(
        self, audio_16k: np.ndarray, on_progress: Optional[Callable[[float], None]] = None
    ) -> list[Turn]:
        """Who speaks when. on_progress gets the part done, from 0 to 1."""
        audio = np.asarray(audio_16k, dtype=np.float32)
        if len(audio) < MIN_AUDIO_DURATION * SAMPLE_RATE:
            return []
        d = self._ensure_diarizer()
        if on_progress:
            def _report(done: int, total: int) -> int:
                on_progress(done / max(total, 1))
                return 0

            result = d.process(audio, callback=_report).sort_by_start_time()
        else:
            result = d.process(audio).sort_by_start_time()
        return [
            Turn(start=item.start, end=item.end, cluster=item.speaker)
            for item in result
        ]

    def embed(self, audio_16k: np.ndarray) -> list[float]:
        audio = np.asarray(audio_16k, dtype=np.float32)
        if len(audio) < MIN_AUDIO_DURATION * SAMPLE_RATE:
            return []
        ex = self._ensure_embedder()
        s = ex.create_stream()
        s.accept_waveform(SAMPLE_RATE, audio)
        s.input_finished()
        if not ex.is_ready(s):
            return []
        vector = ex.compute(s)
        return [float(v) for v in vector]


def merge_turns(
    turns: list[Turn], max_gap: float = 1.0, max_len: float = 28.0
) -> list[Turn]:
    if not turns:
        return []
    sorted_turns = sorted(turns, key=lambda t: t.start)
    merged: list[Turn] = [Turn(start=sorted_turns[0].start, end=sorted_turns[0].end, cluster=sorted_turns[0].cluster)]
    for t in sorted_turns[1:]:
        prev = merged[-1]
        gap = t.start - prev.end
        if (
            t.cluster == prev.cluster
            and gap <= max_gap
            and (t.end - prev.start) <= max_len
        ):
            prev.end = t.end
        else:
            merged.append(Turn(start=t.start, end=t.end, cluster=t.cluster))
    return merged


def cluster_embeddings(
    audio: np.ndarray,
    turns: list[Turn],
    embed,
) -> dict[int, list[float]]:
    audio = np.asarray(audio, dtype=np.float32)
    result: dict[int, list[float]] = {}

    # Group turns by cluster
    by_cluster: dict[int, list[Turn]] = {}
    for t in turns:
        by_cluster.setdefault(t.cluster, []).append(t)

    for cluster_id, cluster_turns in by_cluster.items():
        # Filter turns >= 1.5s, sort longest first
        eligible = [t for t in cluster_turns if (t.end - t.start) >= 1.5]
        eligible.sort(key=lambda t: t.end - t.start, reverse=True)

        total_duration = 0.0
        max_total = 60.0
        vectors: list[list[float]] = []

        for t in eligible:
            duration = t.end - t.start
            if total_duration + duration > max_total:
                # Take what we can
                remaining = max_total - total_duration
                if remaining < 1.5:
                    break
                duration = remaining
            start_sample = int(t.start * SAMPLE_RATE)
            end_sample = int((t.start + duration) * SAMPLE_RATE)
            segment = audio[start_sample:end_sample]
            vec = embed(segment)
            if vec:
                vec_arr = np.asarray(vec, dtype=np.float64)
                norm = np.linalg.norm(vec_arr)
                if norm > 0:
                    vec_arr = vec_arr / norm
                vectors.append(vec_arr.tolist())
                total_duration += duration
            if total_duration >= max_total:
                break

        if vectors:
            avg = np.mean(vectors, axis=0)
            norm = np.linalg.norm(avg)
            if norm > 0:
                avg = avg / norm
            result[cluster_id] = avg.tolist()

    return result


def fit_to_count(audio: np.ndarray, turns: list[Turn], embed, count: int) -> list[Turn]:
    """Regroup the voices found into the number of people the owner says there were.

    Asking the library for that number directly lets a cough or a stray noise take
    one of the places. So the voices heard for a while are joined first, most alike
    first, and every short one then goes to whichever it sounds closest to.
    """
    seconds: dict[int, float] = {}
    for turn in turns:
        seconds[turn.cluster] = seconds.get(turn.cluster, 0.0) + turn.end - turn.start
    if len(seconds) <= count:
        return turns
    found = cluster_embeddings(audio, turns, embed)
    if not found:
        return turns
    vectors = {c: np.asarray(v, dtype=np.float64) for c, v in found.items()}
    ranked = sorted(vectors, key=lambda c: -seconds[c])
    major = [c for c in ranked if seconds[c] >= MAJOR_SECONDS]
    if len(major) < count:
        major = ranked[:count]

    def _centre(group: list[int]) -> np.ndarray:
        total = sum(vectors[c] * seconds[c] for c in group)
        return total / (np.linalg.norm(total) or 1.0)

    groups = [[c] for c in major]
    centres = [_centre(g) for g in groups]
    while len(groups) > count:
        alike = np.array(centres) @ np.array(centres).T
        np.fill_diagonal(alike, -np.inf)
        a, b = sorted(np.unravel_index(int(np.argmax(alike)), alike.shape))
        groups[a] += groups.pop(b)
        centres.pop(b)
        centres[a] = _centre(groups[a])

    place = {c: i for i, group in enumerate(groups) for c in group}
    for c in vectors:
        if c not in place:
            place[c] = int(np.argmax(np.array(centres) @ vectors[c]))
    # A voice too brief to compare goes with whoever spoke nearest in time
    placed = [t for t in turns if t.cluster in place]
    return [
        Turn(
            t.start,
            t.end,
            place[t.cluster]
            if t.cluster in place
            else place[min(placed, key=lambda o: abs(o.start - t.start)).cluster],
        )
        for t in turns
    ]


class VoiceStore:
    def __init__(self, path: Path) -> None:
        self._path = Path(path)
        self._speakers: list[dict] = []
        self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            self._speakers = data.get("speakers", [])
        except (OSError, json.JSONDecodeError, KeyError, TypeError):
            self._speakers = []

    def _save(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_suffix(".tmp")
        data = {"speakers": self._speakers}
        tmp_path.write_text(json.dumps(data), encoding="utf-8")
        tmp_path.replace(self._path)

    def match(self, emb: list[float]) -> tuple[str | None, float]:
        if not emb:
            return (None, 0.0)
        emb_arr = np.asarray(emb, dtype=np.float64)
        emb_norm = np.linalg.norm(emb_arr)
        if emb_norm == 0:
            return (None, 0.0)
        emb_arr = emb_arr / emb_norm

        best_name: str | None = None
        best_score = 0.0

        for speaker in self._speakers:
            for stored_emb in speaker.get("embeddings", []):
                if len(stored_emb) != len(emb):
                    continue
                stored_arr = np.asarray(stored_emb, dtype=np.float64)
                stored_norm = np.linalg.norm(stored_arr)
                if stored_norm == 0:
                    continue
                stored_arr = stored_arr / stored_norm
                score = float(np.dot(emb_arr, stored_arr))
                if score > best_score:
                    best_score = score
                    best_name = speaker["name"]

        return (best_name, best_score)

    def remember(self, name: str, emb: list[float], is_me: bool = False) -> None:
        # Find speaker by name case-insensitively
        target = None
        for speaker in self._speakers:
            if speaker["name"].lower() == name.lower():
                target = speaker
                break

        if target is None:
            target = {
                "id": str(uuid.uuid4()),
                "name": name,
                "is_me": False,
                "embeddings": [],
            }
            self._speakers.append(target)

        if emb:
            target["embeddings"].append(list(emb))
            # Keep only last 10
            if len(target["embeddings"]) > 10:
                target["embeddings"] = target["embeddings"][-10:]

        if is_me:
            for speaker in self._speakers:
                speaker["is_me"] = speaker is target

        self._save()

    def me(self) -> str | None:
        for speaker in self._speakers:
            if speaker.get("is_me"):
                return speaker["name"]
        return None

    def list(self) -> list[dict]:
        return [
            {
                "id": s["id"],
                "name": s["name"],
                "is_me": s.get("is_me", False),
                "samples": len(s.get("embeddings", [])),
            }
            for s in self._speakers
        ]

    def rename(self, speaker_id: str, name: str) -> bool:
        for speaker in self._speakers:
            if speaker["id"] == speaker_id:
                speaker["name"] = name
                self._save()
                return True
        return False

    def forget(self, speaker_id: str) -> bool:
        for i, speaker in enumerate(self._speakers):
            if speaker["id"] == speaker_id:
                self._speakers.pop(i)
                self._save()
                return True
        return False


def assign_labels(
    channel: str,
    clusters: dict[int, list[float]],
    store: VoiceStore,
    start_index: int,
) -> dict[int, Label]:
    MATCH = 0.6
    SUGGEST = 0.45

    if not clusters:
        return {}

    # Step 1: Get match for every cluster
    cluster_matches: dict[int, tuple[str | None, float]] = {}
    for cid, emb in clusters.items():
        cluster_matches[cid] = store.match(emb)

    # Step 2: Apply names with score >= 0.6, highest score wins per name
    # Collect all (name, score, cluster_id) for score >= MATCH
    candidates: list[tuple[str, float, int]] = []
    for cid, (name, score) in cluster_matches.items():
        if name is not None and score >= MATCH:
            candidates.append((name, score, cid))

    # Sort by score descending, assign each name to highest-scoring cluster
    candidates.sort(key=lambda x: x[1], reverse=True)
    applied_names: set[str] = set()
    applied_clusters: set[int] = set()
    name_assignment: dict[int, str] = {}

    for name, score, cid in candidates:
        if name in applied_names:
            continue
        if cid in applied_clusters:
            continue
        applied_names.add(name)
        applied_clusters.add(cid)
        name_assignment[cid] = name

    # Build result
    result: dict[int, Label] = {}
    unmatched_clusters: list[int] = []

    for cid in sorted(clusters.keys()):
        if cid in name_assignment:
            result[cid] = Label(name=name_assignment[cid])
        else:
            unmatched_clusters.append(cid)

    # Step 3: Doubtful matches only suggest a name; they are still numbered
    suggestions: dict[int, str] = {}
    used: set[str] = set(applied_names)
    for cid in unmatched_clusters:
        name, score = cluster_matches[cid]
        if name is not None and SUGGEST <= score < MATCH and name not in used:
            suggestions[cid] = name
            used.add(name)

    # Step 4: A single unmatched voice on the microphone is the owner
    if channel == "mic" and len(clusters) == 1 and unmatched_clusters:
        result[unmatched_clusters[0]] = Label(name=store.me() or "You")
        return result

    # Step 5: Remaining unmatched get "Speaker N"
    for n, cid in enumerate(unmatched_clusters, start=start_index):
        result[cid] = Label(name=f"Speaker {n}", suggestion=suggestions.get(cid))

    return result
