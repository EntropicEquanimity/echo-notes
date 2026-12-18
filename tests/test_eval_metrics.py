"""The numbers in the quality tables come from these functions."""
from __future__ import annotations

import pytest

from evals.metrics import (
    diarization_error,
    error_rate,
    main_labels,
    memory_outcome,
    mixed_tokens,
    normalize_chars,
    normalize_words,
    tally,
)

REF = [(0, 10, "A"), (10, 20, "B")]


def test_words_ignore_case_and_punctuation():
    assert normalize_words("Hello, World — it's 5 o'clock!") == "hello world its 5 oclock"


def test_chinese_ignores_script_spacing_and_punctuation():
    assert normalize_chars("學習 中文。") == "学习中文"


def test_mixed_tokens_split_ideographs_but_not_words():
    assert mixed_tokens("我们 use Zoom, 好吗?") == ["我", "们", "use", "zoom", "好", "吗"]


def test_word_errors_by_kind():
    result = error_rate(["the cat sat"], ["the bat sat down"], "word")

    assert (result["substitutions"], result["insertions"], result["deletions"]) == (1, 1, 0)
    assert result["ref_units"] == 3
    assert result["errors"] == 2
    assert result["rate"] == pytest.approx(2 / 3)


def test_an_empty_hypothesis_is_all_deletions():
    result = error_rate(["今天天气"], [""], "char")

    assert (result["deletions"], result["rate"]) == (4, 1.0)


def test_the_rate_is_over_the_whole_corpus():
    assert error_rate(["a b c d", "e"], ["a b c d", "x"], "word")["rate"] == pytest.approx(0.2)


def test_mixed_unit_counts_ideographs_and_words():
    result = error_rate(["我们 use Zoom"], ["我 use zoom"], "mixed")

    assert (result["errors"], result["ref_units"]) == (1, 4)


def test_no_reference_units_gives_no_rate():
    assert error_rate(["。"], ["x"], "char")["rate"] is None


@pytest.mark.parametrize(
    "hyp, missed, false_alarm, confusion, der",
    [
        ([(0, 10, "1"), (10, 20, "2")], 0, 0, 0, 0.0),
        ([(0, 20, "1")], 0, 0, 10, 0.5),
        ([(0, 10, "1")], 10, 0, 0, 0.5),
        ([(0, 10, "1"), (10, 20, "2"), (20, 25, "2")], 0, 5, 0, 0.25),
    ],
    ids=["perfect", "one-label", "half-missed", "extra-speech"],
)
def test_diarization_errors(hyp, missed, false_alarm, confusion, der):
    result = diarization_error(REF, hyp)

    assert result["missed"] == pytest.approx(missed)
    assert result["false_alarm"] == pytest.approx(false_alarm)
    assert result["confusion"] == pytest.approx(confusion)
    assert result["total"] == pytest.approx(20)
    assert result["der"] == pytest.approx(der)


def test_the_collar_forgives_a_late_boundary():
    result = diarization_error(REF, [(0, 10.2, "1"), (10.2, 20, "2")], collar=0.25)

    assert result["der"] == pytest.approx(0.0)


def test_overlapping_speech_counts_each_speaker():
    ref = [(0, 10, "A"), (5, 10, "B")]
    hyp = [(0, 10, "1")]

    scored = diarization_error(ref, hyp)
    assert (scored["total"], scored["missed"]) == (pytest.approx(15), pytest.approx(5))

    skipped = diarization_error(ref, hyp, skip_overlap=True)
    assert (skipped["total"], skipped["der"]) == (pytest.approx(5), 0.0)


def test_no_reference_speech_has_no_rate():
    assert diarization_error([], [(0, 1, "1")])["der"] is None


def test_a_label_belongs_only_to_the_person_it_mostly_is():
    hyp = [(0, 12, "Speaker 1")]

    assert main_labels(REF, hyp) == {"A": "Speaker 1", "B": None}


def test_the_longest_of_a_persons_labels_wins():
    hyp = [(0, 3, "x"), (3, 10, "y"), (10, 20, "z")]

    assert main_labels(REF, hyp) == {"A": "y", "B": "z"}


@pytest.mark.parametrize(
    "label, suggestion, known, outcome",
    [
        (None, None, True, "not_separated"),
        ("Speaker 1", "Ana", True, "asked_right"),
        ("Speaker 1", "Ben", True, "asked_wrong"),
        ("Speaker 1", None, True, "unnamed"),
        ("Ana", None, True, "named_right"),
        ("Ben", None, True, "named_wrong"),
        ("Speaker 1", "Ana", False, "asked_wrong"),
        ("Ana", None, False, "named_wrong"),
        ("Speaker 1", None, False, "unnamed"),
    ],
)
def test_memory_outcomes(label, suggestion, known, outcome):
    assert memory_outcome("Ana", label, suggestion, known) == outcome


def test_tally_lists_every_outcome():
    assert tally([])["trials"] == 0
    assert len(tally([])) == 7
    assert tally(["unnamed", "unnamed", "named_right"])["unnamed"] == 2
