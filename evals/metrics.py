"""Error rates for text, speaker turns and remembered voices. Pure functions: no models, no files."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import Iterator

import jiwer
import numpy as np
from scipy.optimize import linear_sum_assignment

Segment = tuple[float, float, str]  # start, end, speaker

_APOSTROPHES = str.maketrans("", "", "'’‘ʼ")
_IDEOGRAPHS = "㐀-䶿一-鿿豈-﫿\U00020000-\U0003134f"
_TOKEN = re.compile(rf"[{_IDEOGRAPHS}]|[^\s{_IDEOGRAPHS}]+")
_NUMBERED = re.compile(r"Speaker \d+")  # what the app calls a voice it has not named
_OUTCOMES = (
    "not_separated",
    "asked_right",
    "asked_wrong",
    "unnamed",
    "named_right",
    "named_wrong",
)


@lru_cache(maxsize=None)
def _converter():
    from opencc import OpenCC

    return OpenCC("t2s")


def _simplified(text: str) -> str:
    """One script for both sides: the app writes traditional, the datasets simplified."""
    return _converter().convert(unicodedata.normalize("NFKC", text))


def normalize_words(text: str) -> str:
    """Words only, so case and punctuation do not count as mistakes."""
    text = unicodedata.normalize("NFKC", text).lower().translate(_APOSTROPHES)
    text = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in text)
    return " ".join(text.split())


def normalize_chars(text: str) -> str:
    """Characters only, for Chinese: no punctuation, and no spaces to disagree about."""
    text = _simplified(text).lower()
    return "".join(c for c in text if unicodedata.category(c)[0] not in "PSZC")


def mixed_tokens(text: str) -> list[str]:
    """Chinese by character and everything else by word, for sentences that switch language."""
    return _TOKEN.findall(normalize_words(_simplified(text)))


_UNITS = {
    "word": lambda text: normalize_words(text).split(),
    "char": lambda text: list(normalize_chars(text)),
    "mixed": mixed_tokens,
}


def error_rate(refs: list[str], hyps: list[str], unit: str) -> dict:
    """Errors over all the texts together, so a long recording weighs more than a short one."""
    split = _UNITS[unit]
    out = jiwer.process_words(
        [" ".join(split(text)) for text in refs], [" ".join(split(text)) for text in hyps]
    )
    errors = out.substitutions + out.deletions + out.insertions
    ref_units = out.hits + out.substitutions + out.deletions
    return {
        "rate": errors / ref_units if ref_units else None,
        "errors": errors,
        "substitutions": out.substitutions,
        "deletions": out.deletions,
        "insertions": out.insertions,
        "ref_units": ref_units,
    }


def _sweep(
    ref: list[Segment], hyp: list[Segment], collar: float = 0.0, skip_overlap: bool = False
) -> Iterator[tuple[float, set[str], set[str]]]:
    """(seconds, reference speakers, hypothesis labels) for each stretch of scored time."""
    events: list[tuple[float, int, str, str]] = []
    for kind, segments in (("ref", ref), ("hyp", hyp)):
        for start, end, speaker in segments:
            if end <= start:
                continue
            events += [(start, 1, kind, speaker), (end, -1, kind, speaker)]
            if kind == "ref" and collar > 0:
                for edge in (start, end):
                    events += [(edge - collar, 1, "collar", ""), (edge + collar, -1, "collar", "")]
    events.sort(key=lambda event: event[0])

    active: dict[str, Counter] = {"ref": Counter(), "hyp": Counter(), "collar": Counter()}
    previous = 0.0
    for moment, step, kind, speaker in events:
        if moment > previous and not +active["collar"]:
            people = set(+active["ref"])
            if not (skip_overlap and len(people) > 1):
                yield moment - previous, people, set(+active["hyp"])
        previous = moment
        active[kind][speaker] += step


def diarization_error(
    ref: list[Segment], hyp: list[Segment], collar: float = 0.0, skip_overlap: bool = False
) -> dict:
    """NIST diarization error: speech missed, invented or given to the wrong person.

    `collar` seconds on each side of every reference boundary are not scored.
    """
    stretches = list(_sweep(ref, hyp, collar, skip_overlap))
    people = sorted({p for _, active, _ in stretches for p in active})
    labels = sorted({label for _, _, active in stretches for label in active})
    together = np.zeros((len(people), len(labels)))
    for seconds, active_people, active_labels in stretches:
        for person in active_people:
            for label in active_labels:
                together[people.index(person), labels.index(label)] += seconds
    rows, columns = linear_sum_assignment(together, maximize=True)
    mapping = {people[r]: labels[c] for r, c in zip(rows, columns) if together[r, c] > 0}

    total = missed = false_alarm = confusion = 0.0
    for seconds, active_people, active_labels in stretches:
        expected, found = len(active_people), len(active_labels)
        correct = sum(mapping.get(person) in active_labels for person in active_people)
        total += seconds * expected
        missed += seconds * max(0, expected - found)
        false_alarm += seconds * max(0, found - expected)
        confusion += seconds * (min(expected, found) - correct)
    return {
        "der": (missed + false_alarm + confusion) / total if total else None,
        "missed": missed,
        "false_alarm": false_alarm,
        "confusion": confusion,
        "total": total,
    }


def main_labels(ref: list[Segment], hyp: list[Segment]) -> dict[str, str | None]:
    """The label that stands for each person: the one they would be asked to put a name to."""
    together: Counter = Counter()  # (label, person) -> seconds
    for seconds, people, labels in _sweep(ref, hyp):
        for label in labels:
            for person in people:
                together[label, person] += seconds

    owner: dict[str, str] = {}
    for label, person in sorted(together):
        if label not in owner or together[label, person] > together[label, owner[label]]:
            owner[label] = person

    return {
        person: max(
            (label for label, whose in owner.items() if whose == person),
            key=lambda label: together[label, person],
            default=None,
        )
        for person in sorted({speaker for _, _, speaker in ref})
    }


def memory_outcome(
    speaker: str, label: str | None, suggestion: str | None, known: bool
) -> str:
    """What the app did with one voice. `known`: the person had been remembered beforehand."""
    if label is None:
        return "not_separated"
    if _NUMBERED.fullmatch(label):
        if not suggestion:
            return "unnamed"
        return "asked_right" if known and suggestion == speaker else "asked_wrong"
    return "named_right" if known and label == speaker else "named_wrong"


def tally(outcomes: list[str]) -> dict[str, int]:
    """How often each outcome happened, listing the ones that never did."""
    counts = Counter(outcomes)
    return {**{name: counts[name] for name in _OUTCOMES}, "trials": len(outcomes)}
