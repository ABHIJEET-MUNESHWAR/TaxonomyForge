"""The agentic layer: grounding, labelling and judging.

The theme running through this file is that the LLM is a *suggestion engine
behind a verifier*, never an authority. Every test either checks that a good
suggestion is accepted, or that a bad one is rejected in favour of the
deterministic fallback.
"""

from __future__ import annotations

import pytest

from taxonomyforge.adapters.agent.client import ScriptedChatClient
from taxonomyforge.adapters.agent.judge import AgenticJudge, HeuristicJudge
from taxonomyforge.adapters.agent.labeler import AgenticLabeler, DeterministicLabeler
from taxonomyforge.adapters.agent.verify import GroundingVerifier, collect_evidence
from taxonomyforge.domain.errors import BudgetExceededError, LabelUnavailableError
from taxonomyforge.observability.metrics import new_metrics
from taxonomyforge.resilience import PolicyConfig, ResiliencePolicy, RetryPolicy

EXAMPLES = (
    "the csv export fails for large reports",
    "exporting a report to csv times out",
    "csv export never finishes for big reports",
)
PHRASES = ("csv export", "large reports", "export fails")


def policy() -> ResiliencePolicy:
    return ResiliencePolicy(PolicyConfig(retry=RetryPolicy(max_attempts=1, base_delay=0.0, jitter=False)))


class TestEvidence:
    def test_evidence_is_collected_from_examples_and_phrases(self) -> None:
        evidence = collect_evidence(EXAMPLES, PHRASES)
        assert "csv" in evidence.vocabulary
        assert "export" in evidence.vocabulary

    def test_a_stem_covers_its_inflections(self) -> None:
        # "export fails" must be judged grounded by a corpus that says "failing".
        evidence = collect_evidence(("the export is failing",), ())
        assert evidence.covers("fails", tolerance=1)

    def test_a_near_miss_is_covered_within_the_tolerance(self) -> None:
        # OCR and typos are normal in customer feedback; one edit is not a
        # hallucination.
        assert collect_evidence(("checkout is broken",), ()).covers("chekout", tolerance=1)

    def test_an_unrelated_word_is_not_covered(self) -> None:
        assert not collect_evidence(EXAMPLES, PHRASES).covers("blockchain", tolerance=1)

    def test_empty_evidence_covers_nothing(self) -> None:
        assert not collect_evidence((), ()).covers("anything", tolerance=1)


class TestGroundingVerifier:
    def test_a_grounded_label_is_accepted(self) -> None:
        report = GroundingVerifier().verify("CSV export fails", collect_evidence(EXAMPLES, PHRASES))
        assert report.ok

    def test_an_invented_label_is_rejected(self) -> None:
        # The failure mode this whole module exists to prevent: a plausible,
        # fluent label describing a theme that is not in the data.
        report = GroundingVerifier().verify("Blockchain migration roadmap", collect_evidence(EXAMPLES, PHRASES))
        assert not report.ok
        assert report.reason

    def test_stopwords_do_not_count_as_grounding(self) -> None:
        # A label of pure filler would otherwise score 100% grounded and say
        # nothing at all.
        report = GroundingVerifier().verify("the and of it", collect_evidence(EXAMPLES, PHRASES))
        assert not report.ok

    def test_an_empty_label_is_rejected(self) -> None:
        assert not GroundingVerifier().verify("   ", collect_evidence(EXAMPLES, PHRASES)).ok

    def test_an_over_long_label_is_rejected(self) -> None:
        long_label = " ".join(["export"] * 20)
        assert not GroundingVerifier(max_words=6).verify(long_label, collect_evidence(EXAMPLES, PHRASES)).ok

    def test_a_partially_grounded_label_passes_when_the_ratio_allows(self) -> None:
        report = GroundingVerifier(min_grounded_ratio=0.5).verify(
            "csv export nightmare", collect_evidence(EXAMPLES, PHRASES)
        )
        assert report.ok

    def test_the_ratio_can_be_tightened_to_demand_full_grounding(self) -> None:
        report = GroundingVerifier(min_grounded_ratio=1.0).verify(
            "csv export nightmare", collect_evidence(EXAMPLES, PHRASES)
        )
        assert not report.ok

    def test_the_report_names_the_ungrounded_terms(self) -> None:
        report = GroundingVerifier().verify("blockchain rollout", collect_evidence(EXAMPLES, PHRASES))
        assert "blockchain" in report.reason


class TestDeterministicLabeler:
    async def test_it_names_a_cluster_from_its_own_vocabulary(self) -> None:
        label, _description = await DeterministicLabeler().label(EXAMPLES, PHRASES)
        assert label
        assert any(word in label.lower() for word in ("csv", "export", "report"))

    async def test_it_is_deterministic(self) -> None:
        labeler = DeterministicLabeler()
        assert await labeler.label(EXAMPLES, PHRASES) == await labeler.label(EXAMPLES, PHRASES)

    async def test_it_always_produces_something_usable(self) -> None:
        # This is the floor the whole service stands on: if this can return an
        # empty label, induction can produce an invalid node.
        label, _description = await DeterministicLabeler().label(("x",), ())
        assert label.strip()

    async def test_it_refuses_when_there_is_nothing_to_name(self) -> None:
        with pytest.raises(LabelUnavailableError):
            await DeterministicLabeler().label((), ())


class TestAgenticLabeler:
    def _labeler(self, replies, budget: int = 10) -> AgenticLabeler:
        return AgenticLabeler(ScriptedChatClient(replies), policy(), new_metrics(), budget=budget)

    async def test_a_grounded_model_label_is_used(self) -> None:
        labeler = self._labeler(['{"label": "CSV export fails", "description": "csv export times out"}'])
        label, _description = await labeler.label(EXAMPLES, PHRASES)
        assert label == "CSV export fails"

    async def test_an_ungrounded_model_label_is_replaced_by_the_fallback(self) -> None:
        # The model invents something fluent and wrong; the verifier catches it
        # and the deterministic labeller takes over.
        labeler = self._labeler(['{"label": "Blockchain migration", "description": "web3"}'])
        label, _description = await labeler.label(EXAMPLES, PHRASES)
        assert "blockchain" not in label.lower()

    async def test_a_malformed_reply_falls_back_rather_than_failing(self) -> None:
        labeler = self._labeler(["I'm sorry, I can't do that"])
        label, _description = await labeler.label(EXAMPLES, PHRASES)
        assert label

    async def test_json_wrapped_in_prose_is_still_parsed(self) -> None:
        # Models pad answers with commentary; refusing those would throw away
        # perfectly good labels.
        labeler = self._labeler(['Sure! {"label": "CSV export fails", "description": ""} Hope that helps.'])
        label, _description = await labeler.label(EXAMPLES, PHRASES)
        assert label == "CSV export fails"

    async def test_an_ungrounded_description_is_dropped_but_the_label_survives(self) -> None:
        labeler = self._labeler(['{"label": "CSV export fails", "description": "caused by a blockchain outage"}'])
        label, description = await labeler.label(EXAMPLES, PHRASES)
        assert label == "CSV export fails"
        assert "blockchain" not in description.lower()

    async def test_a_transport_failure_falls_back(self) -> None:
        labeler = AgenticLabeler(_BrokenClient(), policy(), new_metrics())
        label, _description = await labeler.label(EXAMPLES, PHRASES)
        assert label

    async def test_the_call_budget_is_enforced(self) -> None:
        # A pathological retrain with 500 clusters must not silently spend 500
        # LLM calls; past the budget it degrades instead.
        labeler = self._labeler(['{"label": "CSV export fails", "description": ""}'] * 5, budget=1)
        await labeler.label(EXAMPLES, PHRASES)
        with pytest.raises(BudgetExceededError):
            labeler.charge()

    async def test_the_budget_can_be_reset_between_runs(self) -> None:
        labeler = self._labeler(['{"label": "CSV export fails", "description": ""}'] * 5, budget=1)
        await labeler.label(EXAMPLES, PHRASES)
        labeler.reset_budget()
        label, _description = await labeler.label(EXAMPLES, PHRASES)
        assert label

    async def test_an_empty_cluster_is_refused_before_any_model_call(self) -> None:
        with pytest.raises(LabelUnavailableError):
            await self._labeler(["never used"]).label((), ())


class TestHeuristicJudge:
    async def test_a_matching_label_scores_high(self) -> None:
        score, reason = await HeuristicJudge().score("csv export", EXAMPLES)
        assert score > 0.5
        assert reason

    async def test_an_unrelated_label_scores_zero(self) -> None:
        score, _reason = await HeuristicJudge().score("blockchain rollout", EXAMPLES)
        assert score == 0.0

    async def test_no_examples_scores_zero(self) -> None:
        assert (await HeuristicJudge().score("csv export", ()))[0] == 0.0

    async def test_a_stopword_only_label_scores_zero(self) -> None:
        assert (await HeuristicJudge().score("the and of", EXAMPLES))[0] == 0.0


class TestAgenticJudge:
    async def test_a_model_score_is_used(self) -> None:
        judge = AgenticJudge(
            ScriptedChatClient(['{"score": 0.85, "reason": "all examples are about csv export"}']),
            policy(),
            new_metrics(),
        )
        score, reason = await judge.score("CSV export fails", EXAMPLES)
        assert score == pytest.approx(0.85)
        assert reason

    async def test_an_out_of_range_score_is_clamped_not_discarded(self) -> None:
        # A model returning 1.5 is confidently positive; throwing the answer away
        # over a range error would lose real signal.
        judge = AgenticJudge(ScriptedChatClient(['{"score": 1.5}']), policy(), new_metrics())
        assert (await judge.score("CSV export fails", EXAMPLES))[0] == 1.0

    async def test_a_malformed_reply_degrades_to_the_heuristic(self) -> None:
        judge = AgenticJudge(ScriptedChatClient(["no json here"]), policy(), new_metrics())
        score, _reason = await judge.score("csv export", EXAMPLES)
        assert score > 0.0

    async def test_a_transport_failure_degrades_to_the_heuristic(self) -> None:
        # The judge is advisory; it must never be able to fail an induction.
        judge = AgenticJudge(_BrokenClient(), policy(), new_metrics())
        score, _reason = await judge.score("csv export", EXAMPLES)
        assert score > 0.0

    async def test_scores_are_recorded_as_metrics(self) -> None:
        metrics = new_metrics()
        judge = AgenticJudge(ScriptedChatClient(['{"score": 0.5}']), policy(), metrics)
        await judge.score("csv export", EXAMPLES)
        assert b"judge_score" in metrics.export()


class TestScriptedChatClient:
    async def test_it_replays_its_script_in_order(self) -> None:
        client = ScriptedChatClient(["one", "two"])
        assert await client.complete("s", "p") == "one"
        assert await client.complete("s", "p") == "two"

    async def test_it_repeats_the_last_reply_once_exhausted(self) -> None:
        client = ScriptedChatClient(["only"])
        await client.complete("s", "p")
        assert await client.complete("s", "p") == "only"

    async def test_it_records_the_prompts_it_received(self) -> None:
        client = ScriptedChatClient(["ok"])
        await client.complete("system", "user")
        assert client.calls == [("system", "user")]

    async def test_an_empty_script_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            ScriptedChatClient([])


class _BrokenClient:
    async def complete(self, _system: str, _user: str) -> str:
        raise ConnectionError("the model host is unreachable")

    async def aclose(self) -> None:
        return None
