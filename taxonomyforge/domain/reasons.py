"""Deterministic reason mining.

A *reason* is the part of a piece of feedback that says why the customer is
unhappy (or happy): "the export keeps timing out", "billing charged me twice".
Everything downstream - clustering, labelling, the taxonomy itself - is induced
from reasons rather than from raw text, because raw feedback is dominated by
greetings, signatures and boilerplate that cluster beautifully and mean nothing.

This module is **fully deterministic and dependency-free**. That is a product
decision, not a shortcut: it is simultaneously the primary miner (cheap enough to
run on every record at ingest) and the fallback when the LLM is unavailable, so
the service never has an outage mode where it cannot mine reasons at all.

Pipeline
--------
    segment -> tokenise -> negation & intensifier folding -> lemma-lite ->
    candidate phrases -> tf-idf-ish salience -> top-k spans

Complexity: O(n) in characters for segmentation and tokenisation, O(t) in tokens
for phrase generation with a fixed maximum phrase width, so linear overall.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from .errors import ValidationError
from .model import FeedbackRecord, ReasonSpan, RecordId, normalize_text

# Sentence boundaries. Deliberately conservative: splitting "v1.2 broke" on the
# dot would destroy the reason, so a boundary needs terminal punctuation followed
# by whitespace, or a newline.
_SENTENCE_RE = re.compile(r"(?<=[.!?;])\s+|\n+")
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9'\-]*", re.IGNORECASE)

STOPWORDS: frozenset[str] = frozenset(
    """
a about above after again against all am an and any are as at be because been before being below between both but by
can cannot could did do does doing down during each few for from further had has have having he her here hers herself
him himself his how i if in into is it its itself just me more most my myself no nor of off on once only or other our
ours ourselves out over own same she should so some such than that the their theirs them themselves then there these
they this those through to too under until up very was we were what when where which while who whom why will with you
your yours yourself yourselves hi hello hey thanks thank please regards sincerely team guys folks ok okay yeah yep
""".split()
)

# Words that flip polarity. The token that follows one is folded into a single
# unit ("not_working"), so "working" and "not working" never share a cluster.
NEGATIONS: frozenset[str] = frozenset(
    {"not", "no", "never", "cannot", "cant", "wont", "doesnt", "didnt", "isnt", "arent", "wasnt", "none", "without"}
)

# Words that scale intensity. They are dropped from the phrase but boost its
# salience, which is how "completely broken" outranks "broken".
INTENSIFIERS: dict[str, float] = {
    "very": 1.4,
    "really": 1.3,
    "extremely": 1.7,
    "completely": 1.6,
    "totally": 1.5,
    "absolutely": 1.5,
    "constantly": 1.6,
    "always": 1.4,
    "repeatedly": 1.5,
    "super": 1.3,
    "incredibly": 1.5,
    "utterly": 1.6,
}

# Words that mark the clause actually containing a reason. A sentence with one
# is far more likely to be the complaint than the surrounding pleasantries.
REASON_MARKERS: frozenset[str] = frozenset(
    {
        "because",
        "since",
        "so",
        "issue",
        "issues",
        "problem",
        "problems",
        "bug",
        "broken",
        "fails",
        "failed",
        "failing",
        "error",
        "errors",
        "crash",
        "crashes",
        "crashing",
        "slow",
        "timeout",
        "timeouts",
        "missing",
        "wrong",
        "unable",
        "cant",
        "wish",
        "want",
        "need",
        "expected",
        "confusing",
        "difficult",
        "hard",
        "love",
        "great",
        "hate",
        "terrible",
        "charged",
        "refund",
        "billing",
    }
)

# Crude suffix stripping. A real lemmatiser needs a dictionary and a model; this
# collapses the inflections that actually matter for clustering short feedback
# ("crashes"/"crashing" -> "crash") without a dependency.
_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("ingly", ""),
    ("edly", ""),
    ("ies", "y"),
    ("sses", "ss"),
    ("ing", ""),
    ("ied", "y"),
    ("ed", ""),
    ("es", ""),
    ("s", ""),
)

MIN_LEMMA_LENGTH = 4
MAX_PHRASE_WORDS = 3
DEFAULT_TOP_K = 5


def lemma(token: str) -> str:
    """Strip one inflectional suffix if what remains is still a plausible word."""
    lowered = token.lower()
    for suffix, replacement in _SUFFIXES:
        if lowered.endswith(suffix):
            stem = lowered[: -len(suffix)] + replacement
            if len(stem) >= MIN_LEMMA_LENGTH:
                return stem
    return lowered


def segment(text: str) -> tuple[tuple[str, int, int], ...]:
    """Split into sentences, keeping each one's offsets in the original string."""
    cleaned = normalize_text(text)
    if not cleaned:
        return ()
    spans: list[tuple[str, int, int]] = []
    cursor = 0
    for piece in _SENTENCE_RE.split(cleaned):
        stripped = piece.strip()
        if not stripped:
            continue
        start = cleaned.find(stripped, cursor)
        if start < 0:  # pragma: no cover - find always succeeds after normalisation
            start = cursor
        end = start + len(stripped)
        spans.append((stripped, start, end))
        cursor = end
    return tuple(spans)


def tokenize(sentence: str) -> tuple[str, ...]:
    return tuple(match.group(0).lower() for match in _TOKEN_RE.finditer(sentence))


@dataclass(frozen=True, slots=True)
class Phrase:
    """A candidate reason phrase with the weight that earned it."""

    text: str
    weight: float

    def __post_init__(self) -> None:
        if not self.text:
            raise ValidationError("a phrase must have text")


def normalize_tokens(tokens: Sequence[str]) -> tuple[tuple[str, ...], float]:
    """Fold negations, absorb intensifiers, lemmatise, drop stopwords.

    Returns the content tokens and the intensity multiplier the dropped
    intensifiers earned.
    """
    result: list[str] = []
    intensity = 1.0
    negate_next = False
    for token in tokens:
        bare = token.replace("'", "")
        if bare in INTENSIFIERS:
            intensity = max(intensity, INTENSIFIERS[bare])
            continue
        if bare in NEGATIONS:
            negate_next = True
            continue
        base = lemma(bare)
        if not base:
            continue
        if negate_next:
            # A negated stopword still matters: "not the one I wanted".
            result.append(f"not_{base}")
            negate_next = False
            continue
        if base in STOPWORDS:
            continue
        result.append(base)
    if negate_next and result:
        result[-1] = f"not_{result[-1]}"
    return tuple(result), intensity


def candidate_phrases(tokens: Sequence[str], max_words: int = MAX_PHRASE_WORDS) -> tuple[str, ...]:
    """Every contiguous 1..max_words window - the noun-chunk stand-in."""
    if max_words < 1:
        raise ValidationError("max_words must be >= 1")
    phrases: list[str] = []
    for width in range(1, max_words + 1):
        for start in range(len(tokens) - width + 1):
            phrases.append(" ".join(tokens[start : start + width]))
    return tuple(phrases)


def document_frequencies(documents: Iterable[Sequence[str]]) -> Counter[str]:
    """How many documents each phrase appears in. The IDF denominator."""
    frequencies: Counter[str] = Counter()
    for tokens in documents:
        for phrase in set(candidate_phrases(tokens)):
            frequencies[phrase] += 1
    return frequencies


def _idf(phrase: str, frequencies: Counter[str], total: int) -> float:
    """Smoothed inverse document frequency; 1.0 when no corpus is supplied."""
    if total <= 0:
        return 1.0
    return math.log((1.0 + total) / (1.0 + frequencies.get(phrase, 0))) + 1.0


def mine_reasons(
    record: FeedbackRecord,
    *,
    top_k: int = DEFAULT_TOP_K,
    frequencies: Counter[str] | None = None,
    corpus_size: int = 0,
    max_words: int = MAX_PHRASE_WORDS,
) -> tuple[ReasonSpan, ...]:
    """Extract the most salient reason spans from one record.

    Salience combines four signals: phrase length (longer phrases are more
    specific), inverse document frequency (rare phrases are more informative),
    the intensity of any intensifier in the sentence, and a bonus when the
    sentence contains an explicit reason marker.
    """
    if top_k < 1:
        raise ValidationError("top_k must be >= 1")
    sentences = segment(record.text)
    if not sentences:
        return ()
    total = corpus_size or 0
    scored: dict[str, tuple[float, int, int]] = {}
    for sentence, start, end in sentences:
        raw_tokens = tokenize(sentence)
        if not raw_tokens:
            continue
        tokens, intensity = normalize_tokens(raw_tokens)
        if not tokens:
            continue
        marker_bonus = 1.35 if any(token in REASON_MARKERS for token in raw_tokens) else 1.0
        for phrase in candidate_phrases(tokens, max_words):
            width = phrase.count(" ") + 1
            weight = (
                (1.0 + 0.45 * (width - 1)) * _idf(phrase, frequencies or Counter(), total) * intensity * marker_bonus
            )
            previous = scored.get(phrase)
            if previous is None or weight > previous[0]:
                scored[phrase] = (weight, start, end)
    if not scored:
        return ()
    ranked = sorted(scored.items(), key=lambda item: (-item[1][0], item[0]))
    spans: list[ReasonSpan] = []
    for phrase, (weight, start, end) in ranked[:top_k]:
        spans.append(ReasonSpan(record_id=record.id, text=phrase, start=start, end=end, salience=weight))
    return tuple(spans)


def mine_corpus(
    records: Sequence[FeedbackRecord],
    *,
    top_k: int = DEFAULT_TOP_K,
    max_words: int = MAX_PHRASE_WORDS,
) -> dict[RecordId, tuple[ReasonSpan, ...]]:
    """Two passes: build the corpus IDF, then mine each record against it.

    A single pass would score every phrase in the first record as maximally rare,
    so the corpus statistics have to exist before any record is scored.
    """
    if not records:
        return {}
    token_lists: list[tuple[str, ...]] = []
    for record in records:
        tokens: list[str] = []
        for sentence, _start, _end in segment(record.text):
            normalized, _intensity = normalize_tokens(tokenize(sentence))
            tokens.extend(normalized)
        token_lists.append(tuple(tokens))
    frequencies = document_frequencies(token_lists)
    return {
        record.id: mine_reasons(
            record, top_k=top_k, frequencies=frequencies, corpus_size=len(records), max_words=max_words
        )
        for record in records
    }


def reason_text(spans: Sequence[ReasonSpan]) -> str:
    """Flatten spans into the string the embedder sees, highest salience first."""
    ordered = sorted(spans, key=lambda span: (-span.salience, span.text))
    return " ".join(span.text for span in ordered)


def top_keyphrases(spans: Sequence[ReasonSpan], limit: int = 5) -> tuple[str, ...]:
    """The phrases a label generator is allowed to build a label out of."""
    if limit < 1:
        raise ValidationError("limit must be >= 1")
    totals: Counter[str] = Counter()
    for span in spans:
        totals[span.text] += span.salience
    return tuple(phrase for phrase, _score in totals.most_common(limit))
