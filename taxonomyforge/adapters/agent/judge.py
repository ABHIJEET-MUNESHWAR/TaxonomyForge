"""LLM-as-judge: a second opinion on whether a label describes its cluster.

The judge answers one narrow question - "do these examples all belong under this
label?" - and returns a number in [0, 1]. It is used as *evidence for the quality
gate*, never as a decision on its own, for two reasons: it is the same class of
model that produced the label (so its errors correlate with the labeller's), and
it is a network dependency that can be down.

Consequently `HeuristicJudge` is the default and the fallback. It scores lexical
overlap between the label and its examples, which is a weak signal, but it is a
*stable* weak signal - it never fails, never drifts between model versions, and
never costs money. The agentic judge is an upgrade layered on top.

Sampling is bounded by the caller. Judging every node on every retrain turns a
20-second induction into a 5-minute one for a signal that is only used to nudge
one threshold.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from ...observability.logging import get_logger
from ...observability.metrics import Metrics
from ...resilience import ResiliencePolicy
from .client import ChatClient

_log = get_logger(__name__)

_WORD_RE = re.compile(r"[a-z0-9][a-z0-9'\-]*")
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)

JUDGE_SYSTEM = (
    "You judge whether a cluster label fits its examples. "
    'Reply with JSON only: {"score": 0.0-1.0, "reason": "one short sentence"}. '
    "1.0 means every example is clearly about the label. 0.0 means none are."
)

_STOPWORDS = frozenset({"a", "an", "and", "the", "to", "of", "in", "on", "for", "is", "it", "i", "we", "my"})


class HeuristicJudge:
    """Lexical-overlap coherence score. Deterministic and always available."""

    __slots__ = ()

    async def score(self, label: str, examples: Sequence[str]) -> tuple[float, str]:
        return self.score_sync(label, examples)

    def score_sync(self, label: str, examples: Sequence[str]) -> tuple[float, str]:
        terms = {word for word in _WORD_RE.findall(label.lower()) if word not in _STOPWORDS}
        if not terms or not examples:
            return 0.0, "no comparable content"
        hits = 0
        for example in examples:
            words = set(_WORD_RE.findall(example.lower()))
            # An example counts as covered if it contains any label term or a
            # word that extends one ("crash" covering "crashes").
            if terms & words or any(word.startswith(term) for term in terms for word in words if len(term) >= 4):
                hits += 1
        score = hits / len(examples)
        return score, f"{hits}/{len(examples)} examples share vocabulary with the label"


class AgenticJudge:
    """LLM judge that degrades to the heuristic on any failure."""

    __slots__ = ("_client", "_fallback", "_metrics", "_policy")

    def __init__(
        self,
        client: ChatClient,
        policy: ResiliencePolicy,
        metrics: Metrics,
        *,
        fallback: HeuristicJudge | None = None,
    ) -> None:
        self._client = client
        self._policy = policy
        self._metrics = metrics
        self._fallback = fallback or HeuristicJudge()

    async def score(self, label: str, examples: Sequence[str]) -> tuple[float, str]:
        prompt = f"Label: {label}\n\nExamples:\n" + "\n".join(f"- {example[:240]}" for example in examples)
        try:
            raw = await self._policy.execute(lambda: self._client.complete(JUDGE_SYSTEM, prompt))
            score, reason = _parse(raw)
        except Exception as exc:  # noqa: BLE001 - the judge must never fail a run
            _log.warning("judge degraded to heuristic", extra={"error": str(exc)})
            score, reason = await self._fallback.score(label, examples)
            self._metrics.judge_scores.observe(score)
            return score, reason
        self._metrics.judge_scores.observe(score)
        return score, reason


def _parse(raw: str) -> tuple[float, str]:
    match = _JSON_RE.search(raw or "")
    if match is None:
        raise ValueError("judge reply contained no JSON object")
    body = json.loads(match.group(0))
    if not isinstance(body, dict):
        raise ValueError("judge reply was not a JSON object")
    score = float(body.get("score", 0.0))
    # Clamp rather than reject: a model returning 1.5 is confidently positive,
    # and discarding the whole answer over a range error loses real signal.
    return max(0.0, min(1.0, score)), str(body.get("reason", "")).strip()


__all__ = ["AgenticJudge", "HeuristicJudge"]
