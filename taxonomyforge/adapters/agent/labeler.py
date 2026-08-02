"""Label generation: deterministic by default, LLM-assisted when it earns it.

Two implementations of the `LabelGenerator` port.

`DeterministicLabeler` builds a label from the mined key phrases. It is the
default, it needs no network, and it is always correct-by-construction because it
only re-uses words the customer actually wrote. It is also the fallback, which
means the LLM path is a pure *upgrade* - if it fails, degrades or hallucinates,
the service loses some readability and nothing else.

`AgenticLabeler` wraps a chat model in the full safety envelope:

    resilience policy   timeout, retry, breaker, bulkhead, rate limit
    grounding verifier  every candidate label checked against its evidence
    one repair attempt  a rejected label gets exactly one chance to be redone
    fallback            anything still ungrounded loses to the deterministic path

The one-repair rule is deliberate. Unbounded self-correction turns one slow
dependency into an unbounded one, and by the second failure the model is not
going to produce grounded output from the same evidence anyway.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence

from ...domain.errors import BudgetExceededError, LabelUnavailableError
from ...observability.logging import get_logger
from ...observability.metrics import Metrics
from ...resilience import ResiliencePolicy
from .client import ChatClient
from .verify import Evidence, GroundingVerifier, collect_evidence

_log = get_logger(__name__)

MAX_EXAMPLE_CHARS = 240
MAX_DESCRIPTION_CHARS = 200
_UNLIMITED = 2**31 - 1

SYSTEM_PROMPT = (
    "You name clusters of customer feedback. Reply with JSON only: "
    '{"label": "...", "description": "..."}. '
    "The label must be 2-6 words, sentence case, and describe the customer's PROBLEM. "
    "Use only vocabulary that appears in the evidence. Invent no facts, no numbers, no product names. "
    "No marketing adjectives."
)

REPAIR_PROMPT = (
    "Your previous label used words that do not appear in the evidence. "
    "Rewrite it using ONLY words from the key phrases and examples below. JSON only."
)

_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)
_STOPWORDS = frozenset({"a", "an", "and", "the", "to", "of", "in", "on", "for", "is", "it", "i", "we"})


def _title(text: str) -> str:
    stripped = " ".join(text.split())
    return stripped[:1].upper() + stripped[1:] if stripped else stripped


class DeterministicLabeler:
    """Names a cluster from its own key phrases. No network, no surprises."""

    __slots__ = ("_max_words",)

    def __init__(self, max_words: int = 6) -> None:
        self._max_words = max(2, max_words)

    async def label(self, phrases: Sequence[str], examples: Sequence[str], *, hint: str = "") -> tuple[str, str]:
        return self.label_sync(phrases, examples, hint=hint)

    def label_sync(self, phrases: Sequence[str], examples: Sequence[str], *, hint: str = "") -> tuple[str, str]:
        if hint.strip():
            return _title(hint), "Analyst-provided label."
        if not phrases and not examples:
            # A cluster with neither mined phrases nor members cannot be named
            # from anything, and inventing "Cluster 3" would put a meaningless
            # node into a taxonomy that analysts have to trust.
            raise LabelUnavailableError("cannot name a cluster with no phrases and no examples")
        words: list[str] = []
        for phrase in phrases:
            for word in phrase.split():
                lowered = word.lower()
                if lowered in _STOPWORDS or lowered in words:
                    continue
                words.append(lowered)
                if len(words) >= self._max_words:
                    break
            if len(words) >= self._max_words:
                break
        if not words:
            # Nothing was mined: fall back to the first example's opening words
            # rather than a meaningless "Cluster 3".
            source = examples[0] if examples else "unlabelled feedback"
            words = [word.lower() for word in source.split()[: self._max_words]]
        label = _title(" ".join(words)) or "Unlabelled feedback"
        description = f"Derived from {len(phrases)} key phrases across {len(examples)} examples."
        return label, description


class AgenticLabeler:
    """LLM labelling behind resilience, verification and a guaranteed fallback."""

    __slots__ = ("_budget", "_client", "_fallback", "_metrics", "_policy", "_used", "_verifier")

    def __init__(
        self,
        client: ChatClient,
        policy: ResiliencePolicy,
        metrics: Metrics,
        *,
        fallback: DeterministicLabeler | None = None,
        verifier: GroundingVerifier | None = None,
        budget: int = 64,
    ) -> None:
        self._client = client
        self._policy = policy
        self._metrics = metrics
        self._fallback = fallback or DeterministicLabeler()
        self._verifier = verifier or GroundingVerifier()
        self._budget = budget
        self._used = 0

    @property
    def calls_used(self) -> int:
        return self._used

    @property
    def budget_remaining(self) -> int:
        """Calls still available this run; unbounded budgets report as unlimited."""
        return max(0, self._budget - self._used) if self._budget else _UNLIMITED

    def charge(self) -> None:
        """Consume one model call, or refuse.

        The budget is per induction run, not per process: a retrain over 500
        clusters must not be able to spend 500 LLM calls because nobody was
        watching. Every path that reaches the network goes through here.
        """
        if self._budget and self._used >= self._budget:
            raise BudgetExceededError(
                "label generation budget exhausted",
                details={"budget": self._budget, "used": self._used},
            )
        self._used += 1

    def reset_budget(self) -> None:
        """Start a fresh run. Called by the saga, never mid-induction."""
        self._used = 0

    async def label(self, phrases: Sequence[str], examples: Sequence[str], *, hint: str = "") -> tuple[str, str]:
        if hint.strip():
            return _title(hint), "Analyst-provided label."
        if not phrases and not examples:
            raise LabelUnavailableError("cannot name a cluster with no phrases and no examples")
        if self._budget and self._used >= self._budget:
            self._metrics.label_source.labels(source="fallback").inc()
            return await self._fallback.label(phrases, examples)

        evidence = collect_evidence(phrases, examples)
        prompt = _build_prompt(phrases, examples)
        try:
            candidate = await self._ask(SYSTEM_PROMPT, prompt)
        except Exception as exc:  # noqa: BLE001 - degradation is the designed path
            self._metrics.label_source.labels(source="fallback").inc()
            _log.warning("labeller degraded to deterministic", extra={"error": str(exc)})
            return await self._fallback.label(phrases, examples)

        label, description = candidate
        report = self._verifier.verify(label, evidence)
        if report.ok:
            self._metrics.label_source.labels(source="llm").inc()
            self._metrics.label_verification.labels(result="accepted").inc()
            return label, _clean_description(description, evidence, self._verifier)

        self._metrics.label_verification.labels(result="rejected").inc()
        try:
            repaired, repaired_description = await self._ask(
                SYSTEM_PROMPT, f"{REPAIR_PROMPT}\n\nRejected label: {label}\nReason: {report.reason}\n\n{prompt}"
            )
        except Exception:  # noqa: BLE001
            self._metrics.label_source.labels(source="fallback").inc()
            return await self._fallback.label(phrases, examples)

        if self._verifier.verify(repaired, evidence).ok:
            self._metrics.label_source.labels(source="repaired").inc()
            self._metrics.label_verification.labels(result="accepted").inc()
            return repaired, _clean_description(repaired_description, evidence, self._verifier)

        self._metrics.label_verification.labels(result="rejected").inc()
        self._metrics.label_source.labels(source="fallback").inc()
        return await self._fallback.label(phrases, examples)

    async def _ask(self, system: str, user: str) -> tuple[str, str]:
        self.charge()
        raw = await self._policy.execute(lambda: self._client.complete(system, user))
        return _parse(raw)


def _build_prompt(phrases: Sequence[str], examples: Sequence[str]) -> str:
    trimmed = [example[:MAX_EXAMPLE_CHARS] for example in examples]
    return (
        "Key phrases:\n"
        + "\n".join(f"- {phrase}" for phrase in phrases)
        + "\n\nExamples:\n"
        + "\n".join(f"- {example}" for example in trimmed)
    )


def _parse(raw: str) -> tuple[str, str]:
    """Extract `{label, description}` from a reply that may be fenced or chatty."""
    match = _JSON_RE.search(raw or "")
    if match is None:
        raise LabelUnavailableError("model reply contained no JSON object")
    try:
        body = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise LabelUnavailableError("model reply was not valid JSON") from exc
    if not isinstance(body, dict):
        raise LabelUnavailableError("model reply was not a JSON object")
    label = str(body.get("label", "")).strip()
    if not label:
        raise LabelUnavailableError("model reply had no label")
    return _title(label), str(body.get("description", "")).strip()


def _clean_description(description: str, evidence: Evidence, verifier: GroundingVerifier) -> str:
    """Keep the description only if it is also grounded. Truncate, never invent.

    The length limits are relaxed relative to the label - a description is
    allowed to be a sentence - but the grounding requirement is identical.
    """
    trimmed = " ".join(description.split())[:MAX_DESCRIPTION_CHARS]
    if not trimmed:
        return ""
    relaxed = GroundingVerifier(
        tolerance=verifier.tolerance,
        max_words=40,
        max_chars=MAX_DESCRIPTION_CHARS,
        min_grounded_ratio=verifier.min_grounded_ratio,
        typo_tolerance=verifier.typo_tolerance,
    )
    return trimmed if relaxed.verify(trimmed, evidence).ok else ""


__all__ = ["AgenticLabeler", "DeterministicLabeler"]
