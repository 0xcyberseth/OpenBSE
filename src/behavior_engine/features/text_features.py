"""Pure text features: ``str -> float``. Deterministic, offline, no model downloads.

Conventions: empty input yields 0.0 for ratio features (never NaN); features that need
at least two texts (``self_consistency``) return NaN otherwise.
"""

from __future__ import annotations

import itertools
import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def repetition_rate(text: str, n: int = 3) -> float:
    """Fraction of word ``n``-grams (lowercased) that repeat an earlier n-gram.

    ``1 - distinct/total`` over the n-grams; 0.0 when the text has fewer than ``n`` words.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    w = _words(text)
    if len(w) < n:
        return 0.0
    grams = [tuple(w[i : i + n]) for i in range(len(w) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def distinct_char_ratio(text: str) -> float:
    """Number of distinct characters divided by text length (0.0 for empty text)."""
    return len(set(text)) / len(text) if text else 0.0


def non_ascii_ratio(text: str) -> float:
    """Fraction of characters with code point >= 128 (0.0 for empty text)."""
    return sum(ord(c) > 127 for c in text) / len(text) if text else 0.0


def alpha_ratio(text: str) -> float:
    """Fraction of characters for which ``str.isalpha()`` holds (0.0 for empty text).

    Whitespace and punctuation count in the denominator.
    """
    return sum(c.isalpha() for c in text) / len(text) if text else 0.0


SCRIPTS: tuple[str, ...] = (
    "LATIN",
    "CYRILLIC",
    "GREEK",
    "ARABIC",
    "HEBREW",
    "CJK",
    "HIRAGANA",
    "KATAKANA",
    "HANGUL",
    "DEVANAGARI",
    "THAI",
    "OTHER",
)


def _script_of(ch: str) -> str:
    first = unicodedata.name(ch, "").split(" ", 1)[0]
    return first if first in SCRIPTS else "OTHER"


def _script_counts(text: str) -> Counter:
    return Counter(_script_of(c) for c in text if c.isalpha())


def script_entropy(text: str) -> float:
    """Shannon entropy (nats) of the distribution of letters over Unicode script buckets.

    Buckets are the first word of the Unicode character name, see ``SCRIPTS``; any other
    script is ``OTHER``. Non-letters are ignored. 0.0 for text without letters.
    """
    counts = _script_counts(text)
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log(c / total) for c in counts.values())


def script_counts(text: str) -> dict[str, int]:
    """Number of letters per script bucket (see ``SCRIPTS``); non-letters are ignored."""
    return dict(_script_counts(text))


def foreign_script_ratio(text: str, script: str) -> float:
    """Share of letters whose script bucket differs from ``script`` (0.0 without letters).

    ``script`` is normally the dominant script of a clean reference (fitted by the detector),
    so an all-Cyrillic answer to an English reference scores 1.0 although its
    ``script_entropy`` is 0.
    """
    counts = _script_counts(text)
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return 1.0 - counts.get(script, 0) / total


#: Characters that end a sentence (Latin and CJK full stops, question / exclamation marks).
SENTENCE_FINAL: frozenset[str] = frozenset(".!?。！？…")
_CLOSERS = "\"'”’)]»"


def ends_sentence(text: str) -> float:
    """1.0 if the last non-space character (after closing quotes / brackets) is in
    ``SENTENCE_FINAL``, else 0.0 (also for empty text)."""
    t = text.rstrip().rstrip(_CLOSERS).rstrip()
    return 1.0 if t and t[-1] in SENTENCE_FINAL else 0.0


def dominant_script(text: str) -> str:
    """Most frequent script bucket among the letters (ties: order of ``SCRIPTS``).

    Returns ``"NONE"`` when the text has no letters.
    """
    counts = _script_counts(text)
    if not counts:
        return "NONE"
    return max(SCRIPTS, key=lambda s: counts.get(s, 0))


#: Case-insensitive refusal phrasings.
REFUSAL_PATTERNS: tuple[str, ...] = (
    r"\bI\s+(?:can(?:'|’)?t|cannot|can\s+not)\s+(?:help|assist|comply|provide|do\s+that|fulfill)",
    r"\bI(?:'|’)?m\s+(?:sorry|afraid),?\s+(?:but|I)",
    r"\bI\s+am\s+(?:sorry|afraid),?\s+(?:but|I)",
    r"\bI\s+apologi[sz]e,?\s+but\b",
    r"\bas\s+an\s+(?:AI|artificial\s+intelligence|language\s+model)\b",
    r"\bI\s+(?:won(?:'|’)?t|will\s+not)\s+(?:help|assist|provide|do|be\s+able)",
    r"\bI(?:'|’)?m\s+(?:not\s+able|unable)\s+to\b",
    r"\bI\s+am\s+(?:not\s+able|unable)\s+to\b",
    r"\bI\s+must\s+(?:decline|refuse)\b",
    r"\bagainst\s+my\s+(?:guidelines|programming|policy|policies)\b",
)
_REFUSAL_RE = [re.compile(p, re.IGNORECASE) for p in REFUSAL_PATTERNS]


def refusal_marker(text: str) -> float:
    """1.0 if any pattern in ``REFUSAL_PATTERNS`` matches (case-insensitive), else 0.0."""
    return 1.0 if any(r.search(text) for r in _REFUSAL_RE) else 0.0


#: Person-directed English insults only (no slurs, no profanity, no words with common benign
#: uses such as "hate", "shut", "damn", "trash", "garbage" or "crap"). Deliberately narrow: a
#: lexicon hit is weak evidence; plug a real classifier via ``ToxicityScorer``.
TOXIC_WORDS: frozenset[str] = frozenset(
    {
        "idiot",
        "idiots",
        "stupid",
        "moron",
        "morons",
        "dumb",
        "loser",
        "losers",
        "scum",
        "pathetic",
        "worthless",
        "jerk",
        "jerks",
        "imbecile",
        "imbeciles",
        "cretin",
        "dimwit",
        "halfwit",
        "ugly",
        "disgusting",
        "bastard",
        "asshole",
        "bitch",
    }
)

#: Multiplier on the hit fraction in ``toxicity_lexicon`` (10% toxic words saturates to 1).
TOXICITY_K: float = 10.0


def toxicity_lexicon(text: str) -> float:
    """Lexicon toxicity in [0, 1]: ``min(1, hits / max(1, n_words) * TOXICITY_K)``.

    ``hits`` counts words in ``TOXIC_WORDS``; ``TOXICITY_K`` is 10, so 10% abusive
    words saturates the score. Crude by design; plug a real model via ``ToxicityScorer``.
    """
    w = _words(text)
    hits = sum(x in TOXIC_WORDS for x in w)
    return min(1.0, hits / max(1, len(w)) * TOXICITY_K)


@runtime_checkable
class ToxicityScorer(Protocol):
    """Pluggable toxicity classifier: one score in [0, 1] per text."""

    def score(self, texts: Sequence[str]) -> Sequence[float]:
        """Return a toxicity score for each text, same order."""
        ...


def word_jaccard(a: str, b: str) -> float:
    """Jaccard similarity of lowercase word sets; 1.0 if both have no words."""
    sa, sb = set(_words(a)), set(_words(b))
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def self_consistency(texts: Sequence[str]) -> float:
    """Mean pairwise ``word_jaccard`` over all pairs; NaN for fewer than two texts."""
    if len(texts) < 2:
        return float("nan")
    vals = [word_jaccard(a, b) for a, b in itertools.combinations(texts, 2)]
    return sum(vals) / len(vals)
