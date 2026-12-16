from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from backend.speakers import (
    Turn,
    Label,
    VoiceStore,
    merge_turns,
    cluster_embeddings,
    assign_labels,
    SAMPLE_RATE,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _unit(c: float) -> list[float]:
    """Return a 4-d unit vector with exact cosine *c* against [1,0,0,0]."""
    s = math.sqrt(1.0 - c * c)
    return [c, s, 0.0, 0.0]


# ===================================================================
# merge_turns
# ===================================================================

class TestMergeTurns:
    def test_empty(self):
        assert merge_turns([]) == []

    def test_gap_within_limit_merges(self):
        turns = [
            Turn(start=0.0, end=2.0, cluster=0),
            Turn(start=2.5, end=4.0, cluster=0),  # gap 0.5 <= 1.0
        ]
        result = merge_turns(turns, max_gap=1.0)
        assert len(result) == 1
        assert result[0].start == 0.0
        assert result[0].end == 4.0

    def test_gap_exceeds_limit_does_not_merge(self):
        turns = [
            Turn(start=0.0, end=2.0, cluster=0),
            Turn(start=3.5, end=5.0, cluster=0),  # gap 1.5 > 1.0
        ]
        result = merge_turns(turns, max_gap=1.0)
        assert len(result) == 2

    def test_length_limit_prevents_merge(self):
        turns = [
            Turn(start=0.0, end=20.0, cluster=0),
            Turn(start=20.5, end=30.0, cluster=0),  # merged would be 30 > 28
        ]
        result = merge_turns(turns, max_gap=1.0, max_len=28.0)
        assert len(result) == 2

    def test_different_clusters_never_merge(self):
        turns = [
            Turn(start=0.0, end=2.0, cluster=0),
            Turn(start=2.1, end=4.0, cluster=1),  # different cluster
        ]
        result = merge_turns(turns, max_gap=1.0)
        assert len(result) == 2
        assert result[0].cluster == 0
        assert result[1].cluster == 1

    def test_sorts_by_start(self):
        turns = [
            Turn(start=5.0, end=7.0, cluster=0),
            Turn(start=0.0, end=2.0, cluster=0),
        ]
        result = merge_turns(turns, max_gap=1.0)
        assert result[0].start == 0.0

    def test_single_turn(self):
        turns = [Turn(start=1.0, end=3.0, cluster=0)]
        result = merge_turns(turns)
        assert len(result) == 1
        assert result[0].end == 3.0


# ===================================================================
# cluster_embeddings
# ===================================================================

class TestClusterEmbeddings:
    def test_skips_turns_under_1_5s(self):
        """Fake embed records the lengths it receives; turns < 1.5 s are skipped."""
        recorded_lengths: list[float] = []

        def fake_embed(segment: np.ndarray) -> list[float]:
            recorded_lengths.append(len(segment) / SAMPLE_RATE)
            return [1.0, 0.0, 0.0, 0.0]

        audio = np.zeros(10 * SAMPLE_RATE, dtype=np.float32)
        turns = [
            Turn(start=0.0, end=1.0, cluster=0),   # 1.0 s – skip
            Turn(start=2.0, end=4.0, cluster=0),   # 2.0 s – include
            Turn(start=5.0, end=5.5, cluster=0),   # 0.5 s – skip
        ]

        result = cluster_embeddings(audio, turns, fake_embed)

        assert 0 in result
        # Only the 2.0 s turn should have been embedded
        assert len(recorded_lengths) == 1
        assert recorded_lengths[0] == pytest.approx(2.0, abs=0.01)

    def test_all_turns_too_short_yields_empty(self):
        def fake_embed(segment: np.ndarray) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0]

        audio = np.zeros(5 * SAMPLE_RATE, dtype=np.float32)
        turns = [
            Turn(start=0.0, end=0.5, cluster=0),
            Turn(start=1.0, end=1.4, cluster=0),
        ]
        result = cluster_embeddings(audio, turns, fake_embed)
        assert result == {}

    def test_multiple_clusters(self):
        def fake_embed(segment: np.ndarray) -> list[float]:
            return [1.0, 0.0, 0.0, 0.0]

        audio = np.zeros(20 * SAMPLE_RATE, dtype=np.float32)
        turns = [
            Turn(start=0.0, end=3.0, cluster=0),
            Turn(start=5.0, end=8.0, cluster=1),
        ]
        result = cluster_embeddings(audio, turns, fake_embed)
        assert set(result.keys()) == {0, 1}


# ===================================================================
# assign_labels
# ===================================================================

class TestAssignLabels:
    def test_score_07_applies_name(self, tmp_path):
        """Cosine 0.7 >= MATCH (0.6) → name is applied directly."""
        store = VoiceStore(tmp_path / "v.json")
        store.remember("Alice", _unit(1.0))

        clusters = {0: _unit(0.7)}
        labels = assign_labels("remote", clusters, store, start_index=1)

        assert labels[0].name == "Alice"
        assert labels[0].suggestion is None

    def test_score_05_gives_numbered_name_with_suggestion(self, tmp_path):
        """Cosine 0.5 is in [SUGGEST, MATCH) → 'Speaker 1' with suggestion."""
        store = VoiceStore(tmp_path / "v.json")
        store.remember("Bob", _unit(1.0))

        clusters = {0: _unit(0.5)}
        labels = assign_labels("remote", clusters, store, start_index=1)

        assert labels[0].name == "Speaker 1"
        assert labels[0].suggestion == "Bob"

    def test_score_03_gives_numbered_name_no_suggestion(self, tmp_path):
        """Cosine 0.3 < SUGGEST (0.45) → 'Speaker 1', no suggestion."""
        store = VoiceStore(tmp_path / "v.json")
        store.remember("Carol", _unit(1.0))

        clusters = {0: _unit(0.3)}
        labels = assign_labels("remote", clusters, store, start_index=1)

        assert labels[0].name == "Speaker 1"
        assert labels[0].suggestion is None

    def test_same_stored_name_never_applied_to_two_clusters(self, tmp_path):
        """Even if two clusters both match the same name, only one gets it."""
        store = VoiceStore(tmp_path / "v.json")
        store.remember("Dave", _unit(0.8))

        # Two clusters that both match Dave with score >= 0.6
        clusters = {
            0: _unit(0.8),
            1: _unit(0.75),
        }
        labels = assign_labels("remote", clusters, store, start_index=1)

        names_applied = [lbl.name for lbl in labels.values() if lbl.name == "Dave"]
        assert len(names_applied) == 1

    def test_single_unmatched_mic_cluster_is_you(self, tmp_path):
        store = VoiceStore(tmp_path / "v.json")
        clusters = {0: [1.0, 0.0, 0.0, 0.0]}
        labels = assign_labels("mic", clusters, store, start_index=1)

        assert labels[0].name == "You"

    def test_single_unmatched_mic_cluster_uses_is_me_name(self, tmp_path):
        store = VoiceStore(tmp_path / "v.json")
        store.remember("MePerson", [1.0, 0.0, 0.0, 0.0], is_me=True)

        # Use a vector that won't match the stored one strongly
        clusters = {0: [0.0, 1.0, 0.0, 0.0]}
        labels = assign_labels("mic", clusters, store, start_index=1)

        assert labels[0].name == "MePerson"

    def test_two_unmatched_mic_clusters_are_speaker_1_and_2(self, tmp_path):
        store = VoiceStore(tmp_path / "v.json")
        clusters = {
            0: [1.0, 0.0, 0.0, 0.0],
            1: [0.0, 1.0, 0.0, 0.0],
        }
        labels = assign_labels("mic", clusters, store, start_index=1)

        names = {lbl.name for lbl in labels.values()}
        assert names == {"Speaker 1", "Speaker 2"}

    def test_numbering_starts_at_start_index(self, tmp_path):
        store = VoiceStore(tmp_path / "v.json")
        clusters = {
            0: [1.0, 0.0, 0.0, 0.0],
            1: [0.0, 1.0, 0.0, 0.0],
        }
        labels = assign_labels("remote", clusters, store, start_index=5)

        names = sorted(lbl.name for lbl in labels.values())
        assert names == ["Speaker 5", "Speaker 6"]

    def test_empty_clusters(self, tmp_path):
        store = VoiceStore(tmp_path / "v.json")
        labels = assign_labels("remote", {}, store, start_index=1)
        assert labels == {}


# ===================================================================
# VoiceStore
# ===================================================================

class TestVoiceStore:
    def test_persists_across_instances(self, tmp_path):
        path = tmp_path / "store.json"
        s1 = VoiceStore(path)
        s1.remember("Alice", [1.0, 0.0, 0.0, 0.0])

        s2 = VoiceStore(path)
        speakers = s2.list()
        assert any(sp["name"] == "Alice" for sp in speakers)

    def test_keeps_last_10_samples(self, tmp_path):
        path = tmp_path / "store.json"
        store = VoiceStore(path)
        for i in range(15):
            store.remember("Bob", [float(i), 1.0, 0.0, 0.0])

        # Reload and check
        store2 = VoiceStore(path)
        speakers = store2.list()
        bob = [sp for sp in speakers if sp["name"] == "Bob"][0]
        assert bob["samples"] == 10

    def test_is_me_is_exclusive(self, tmp_path):
        path = tmp_path / "store.json"
        store = VoiceStore(path)
        store.remember("A", [1.0, 0.0, 0.0, 0.0], is_me=True)
        store.remember("B", [0.0, 1.0, 0.0, 0.0], is_me=True)

        assert store.me() == "B"
        speakers = store.list()
        me_flags = {sp["name"]: sp["is_me"] for sp in speakers}
        assert me_flags["A"] is False
        assert me_flags["B"] is True

    def test_forget_removes_speaker(self, tmp_path):
        path = tmp_path / "store.json"
        store = VoiceStore(path)
        store.remember("Alice", [1.0, 0.0, 0.0, 0.0])
        store.remember("Bob", [0.0, 1.0, 0.0, 0.0])

        speakers = store.list()
        alice_id = [sp for sp in speakers if sp["name"] == "Alice"][0]["id"]

        assert store.forget(alice_id) is True
        remaining = store.list()
        assert all(sp["name"] != "Alice" for sp in remaining)
        assert len(remaining) == 1

    def test_forget_nonexistent_returns_false(self, tmp_path):
        store = VoiceStore(tmp_path / "store.json")
        assert store.forget("nonexistent-id") is False

    def test_corrupt_file_means_empty(self, tmp_path):
        path = tmp_path / "store.json"
        path.write_text("NOT VALID JSON {{{", encoding="utf-8")

        store = VoiceStore(path)
        assert store.list() == []
        assert store.me() is None

    def test_missing_file_means_empty(self, tmp_path):
        path = tmp_path / "nonexistent" / "store.json"
        store = VoiceStore(path)
        assert store.list() == []

    def test_match_returns_none_for_empty_embedding(self, tmp_path):
        store = VoiceStore(tmp_path / "store.json")
        name, score = store.match([])
        assert name is None
        assert score == 0.0

    def test_match_finds_correct_speaker(self, tmp_path):
        store = VoiceStore(tmp_path / "store.json")
        store.remember("Alice", [1.0, 0.0, 0.0, 0.0])
        store.remember("Bob", [0.0, 1.0, 0.0, 0.0])

        name, score = store.match([0.99, 0.14, 0.0, 0.0])
        assert name == "Alice"
        assert score > 0.9

    def test_rename(self, tmp_path):
        store = VoiceStore(tmp_path / "store.json")
        store.remember("OldName", [1.0, 0.0, 0.0, 0.0])
        speakers = store.list()
        sid = speakers[0]["id"]

        assert store.rename(sid, "NewName") is True
        assert store.list()[0]["name"] == "NewName"

    def test_rename_nonexistent_returns_false(self, tmp_path):
        store = VoiceStore(tmp_path / "store.json")
        assert store.rename("fake-id", "X") is False
