"""Grounding verification for generated labels.

The doctrine this file enforces:

    **The model may choose the words. It may never choose the facts.**

A cluster label is generated from evidence - the mined key phrases and a handful
of verbatim examples. A good label re-uses that vocabulary. A hallucinated label
introduces vocabulary that appears nowhere in the evidence ("SSO provisioning
latency" for a cluster that is entirely about invoice PDFs), and it is
indistinguishable from a good one by reading it, which is exactly why a human
reviewing a hundred labels will not catch it.

So every generated label is checked mechanically before it is allowed near a
taxonomy: content words must be grounded in the evidence, numbers must match a
number that actually appeared, banned marketing filler is rejected, and the label
must be short enough to read in a dashboard column. A rejection is not an error -
it falls back to the deterministic labeller, and the swap is counted so a rising
fallback rate is visible on the dashboard.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

MAX_LABEL_WORDS = 8
MAX_LABEL_CHARS = 60
NUMBER_TOLERANCE = 0.02
STEM_LENGTH = 4
TYPO_MIN_LENGTH = 5
TYPO_TOLERANCE = 1

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9'\-]*")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

BANNED = frozenset(
    {
        "amazing",
        "awesome",
        "best-in-class",
        "cutting-edge",
        "delightful",
        "innovative",
        "leverage",
        "revolutionary",
        "seamless",
        "synergy",
        "world-class",
    }
)

# Function words carry no factual content, so requiring them to be grounded would
# reject every well-formed English phrase.
_FREE = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "during",
        "for",
        "from",
        "in",
        "is",
        "issue",
        "issues",
        "not",
        "of",
        "on",
        "or",
        "problem",
        "problems",
        "the",
        "to",
        "when",
        "with",
    }
)


@dataclass(frozen=True, slots=True)
class Evidence:
    """Everything the model was allowed to see, indexed for checking."""

    tokens: frozenset[str] = field(default_factory=frozenset)
    numbers: frozenset[float] = field(default_factory=frozenset)
    sample_count: int = 0

    @property
    def vocabulary(self) -> frozenset[str]:
        """The exact words the model was shown - the only words it may re-use."""
        return self.tokens

    def covers(self, token: str, *, tolerance: int = 0) -> bool:
        """Decide whether a label word is grounded in what the model was shown.

        Three progressively weaker matches, in order of confidence:

        1. the word appears verbatim;
        2. it shares a stem of at least `STEM_LENGTH` characters with an evidence
           word - "fails" against "failing", "crash" against "crashes". Matching
           on a shared stem rather than a one-directional prefix matters because
           the labeller inflects in both directions;
        3. within `tolerance` single-character edits of a reasonably long evidence
           word. Customer feedback is full of typos and OCR noise, and "chekout"
           is not a hallucination. The length floor keeps short words - where one
           edit spans half the word - out of this branch.
        """
        if token in self.tokens:
            return True
        if len(token) >= STEM_LENGTH:
            stem = token[:STEM_LENGTH]
            if any(word.startswith(stem) for word in self.tokens):
                return True
        if tolerance > 0 and len(token) >= TYPO_MIN_LENGTH:
            return any(len(word) >= TYPO_MIN_LENGTH and _within_edits(token, word, tolerance) for word in self.tokens)
        return False


def _within_edits(left: str, right: str, budget: int) -> bool:
    """Bounded Levenshtein: true when `left` is <= `budget` edits from `right`.

    Bounded because the only question asked is "is this a typo?", and a full
    distance would make grounding O(len^2) per evidence word for an answer that
    is discarded above the budget anyway.
    """
    if abs(len(left) - len(right)) > budget:
        return False
    previous = list(range(len(right) + 1))
    for i, lchar in enumerate(left, start=1):
        current = [i]
        for j, rchar in enumerate(right, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (lchar != rchar)),
            )
        if min(current) > budget:
            return False
        previous = current
    return previous[-1] <= budget


def collect_evidence(phrases: Sequence[str], examples: Sequence[str]) -> Evidence:
    """Build the allowed vocabulary from the exact inputs given to the model."""
    tokens: set[str] = set()
    numbers: set[float] = set()
    for text in [*phrases, *examples]:
        lowered = text.lower()
        tokens.update(_WORD_RE.findall(lowered))
        for raw in _NUMBER_RE.findall(lowered):
            _add_number(numbers, raw)
    return Evidence(tokens=frozenset(tokens), numbers=frozenset(numbers), sample_count=len(examples))


def _add_number(sink: set[float], raw: str) -> None:
    """Register a number plus the variants a model legitimately rewrites it to."""
    try:
        value = float(raw)
    except ValueError:  # pragma: no cover - the regex only matches numerals
        return
    sink.add(value)
    sink.add(round(value))
    sink.add(value * 100.0)  # a ratio rendered as a percentage
    sink.add(value / 100.0)


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """Why a label was accepted or rejected, itemised."""

    ok: bool
    ungrounded: tuple[str, ...] = ()
    unknown_numbers: tuple[float, ...] = ()
    banned: tuple[str, ...] = ()
    too_long: bool = False
    empty: bool = False

    @property
    def reason(self) -> str:
        parts: list[str] = []
        if self.empty:
            parts.append("empty label")
        if self.too_long:
            parts.append("label too long")
        if self.banned:
            parts.append(f"banned words: {', '.join(self.banned)}")
        if self.ungrounded:
            parts.append(f"ungrounded words: {', '.join(self.ungrounded)}")
        if self.unknown_numbers:
            parts.append(f"unsupported numbers: {', '.join(str(value) for value in self.unknown_numbers)}")
        return "; ".join(parts) or "ok"

    def as_dict(self) -> dict[str, object]:
        return {
            "ok": self.ok,
            "ungrounded": list(self.ungrounded),
            "unknown_numbers": list(self.unknown_numbers),
            "banned": list(self.banned),
            "too_long": self.too_long,
            "empty": self.empty,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class GroundingVerifier:
    """Mechanical grounding check. No model in the loop - that would be circular."""

    tolerance: float = NUMBER_TOLERANCE
    max_words: int = MAX_LABEL_WORDS
    max_chars: int = MAX_LABEL_CHARS
    min_grounded_ratio: float = 0.6
    typo_tolerance: int = TYPO_TOLERANCE

    def verify(self, text: str, evidence: Evidence) -> VerificationReport:
        stripped = text.strip()
        if not stripped:
            return VerificationReport(ok=False, empty=True)

        lowered = stripped.lower()
        words = _WORD_RE.findall(lowered)
        too_long = len(words) > self.max_words or len(stripped) > self.max_chars
        banned = tuple(sorted({word for word in words if word in BANNED}))

        content = [word for word in words if word not in _FREE and not _NUMBER_RE.fullmatch(word)]
        ungrounded = tuple(
            sorted({word for word in content if not evidence.covers(word, tolerance=self.typo_tolerance)})
        )
        grounded_ratio = 1.0 - (len(ungrounded) / len(content)) if content else 1.0

        unknown = tuple(
            sorted(
                value
                for value in (float(raw) for raw in _NUMBER_RE.findall(lowered))
                if not self._number_known(value, evidence.numbers)
            )
        )
        ok = not too_long and not banned and not unknown and grounded_ratio >= self.min_grounded_ratio
        return VerificationReport(
            ok=ok,
            ungrounded=ungrounded,
            unknown_numbers=unknown,
            banned=banned,
            too_long=too_long,
        )

    def _number_known(self, value: float, known: Iterable[float]) -> bool:
        for candidate in known:
            scale = max(1.0, abs(candidate))
            if abs(candidate - value) <= self.tolerance * scale:
                return True
        return False


__all__ = [
    "BANNED",
    "Evidence",
    "GroundingVerifier",
    "VerificationReport",
    "collect_evidence",
]
