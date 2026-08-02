"""Reason mining: pulling the *why* out of free text."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from taxonomyforge.domain.errors import ValidationError
from taxonomyforge.domain.model import FeedbackRecord, RecordId, SourceKind, TenantId
from taxonomyforge.domain.reasons import (
    candidate_phrases,
    document_frequencies,
    lemma,
    mine_corpus,
    mine_reasons,
    normalize_tokens,
    reason_text,
    segment,
    tokenize,
    top_keyphrases,
)


def record(text: str, index: int = 0) -> FeedbackRecord:
    return FeedbackRecord(
        id=RecordId(f"r{index}"),
        tenant_id=TenantId("acme"),
        source=SourceKind.SUPPORT_TICKET,
        text=text,
        created_at=datetime(2024, 1, 1, tzinfo=UTC),
    )


class TestLemma:
    @pytest.mark.parametrize(
        ("word", "expected"),
        [("crashes", "crash"), ("failing", "fail"), ("reports", "report"), ("queries", "query")],
    )
    def test_common_inflections_collapse(self, word: str, expected: str) -> None:
        assert lemma(word) == expected

    def test_short_words_are_left_alone(self) -> None:
        # Stripping an "s" from "is" or "as" would produce nonsense tokens that
        # then cluster together for no reason.
        assert lemma("is") == "is"
        assert lemma("as") == "as"


class TestTokenize:
    def test_punctuation_and_case_are_dropped(self) -> None:
        assert tokenize("The CSV, export -- FAILS!") == ("the", "csv", "export", "fails")

    def test_emoji_and_symbols_do_not_produce_tokens(self) -> None:
        assert tokenize("app ☕ crashed 🔥") == ("app", "crashed")

    def test_empty_text_gives_no_tokens(self) -> None:
        assert tokenize("   ") == ()


class TestSegment:
    def test_sentences_split_on_terminators(self) -> None:
        assert len(segment("It crashed. Then it froze! Why?")) == 3

    def test_a_single_clause_is_one_segment(self) -> None:
        assert len(segment("the export failed")) == 1

    def test_segments_carry_offsets_into_the_source(self) -> None:
        text = "It crashed. Then it froze."
        for chunk, start, end in segment(text):
            assert chunk
            assert 0 <= start < end <= len(text)

    def test_blank_input_yields_nothing(self) -> None:
        assert segment("  ") == ()


class TestNormalizeTokens:
    def test_stopwords_are_removed_and_survivors_lemmatised(self) -> None:
        tokens, intensity = normalize_tokens(["the", "reports", "are", "failing"])
        assert tokens == ("report", "fail")
        assert intensity == pytest.approx(1.0)

    def test_an_all_stopword_clause_normalises_to_nothing(self) -> None:
        tokens, _intensity = normalize_tokens(["the", "and", "of"])
        assert tokens == ()

    def test_an_intensifier_raises_the_multiplier_without_becoming_a_token(self) -> None:
        # "very slow" and "slow" are the same reason; the adverb is signal about
        # strength of feeling, not about topic.
        plain, plain_intensity = normalize_tokens(["slow", "export"])
        loud, loud_intensity = normalize_tokens(["very", "slow", "export"])
        assert plain == loud
        assert loud_intensity > plain_intensity


class TestCandidatePhrases:
    def test_unigrams_through_trigrams_are_produced(self) -> None:
        phrases = set(candidate_phrases(["csv", "export", "fail"], max_words=3))
        assert "csv" in phrases
        assert "csv export" in phrases
        assert "csv export fail" in phrases

    def test_max_words_is_respected(self) -> None:
        phrases = candidate_phrases(["a", "b", "c", "d"], max_words=2)
        assert max(len(phrase.split()) for phrase in phrases) == 2

    def test_no_tokens_means_no_phrases(self) -> None:
        assert candidate_phrases([], max_words=3) == ()

    def test_a_non_positive_window_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            candidate_phrases(["a"], max_words=0)


class TestDocumentFrequencies:
    def test_a_term_in_every_document_has_full_frequency(self) -> None:
        frequencies = document_frequencies([["csv"], ["csv"], ["csv"]])
        assert frequencies["csv"] == 3

    def test_repeats_inside_one_document_count_once(self) -> None:
        # Document frequency, not term frequency: a rant that says "billing" ten
        # times is still one document's worth of evidence.
        assert document_frequencies([["billing", "billing", "billing"]])["billing"] == 1


class TestMineReasons:
    def test_the_salient_phrase_is_extracted(self) -> None:
        spans = mine_reasons(record("the csv export fails for large reports"), top_k=3)
        assert spans
        joined = " ".join(span.text for span in spans)
        assert "csv" in joined or "export" in joined

    def test_spans_point_back_into_the_original_text(self) -> None:
        source = "the csv export fails for large reports"
        for span in mine_reasons(record(source), top_k=3):
            assert 0 <= span.start < span.end <= len(source)

    def test_spans_are_ordered_by_descending_salience(self) -> None:
        spans = mine_reasons(record("billing charged my card twice this month"), top_k=5)
        saliences = [span.salience for span in spans]
        assert saliences == sorted(saliences, reverse=True)

    def test_a_record_of_pure_stopwords_yields_no_spans(self) -> None:
        assert mine_reasons(record("the and of it is"), top_k=3) == ()

    def test_top_k_caps_the_output(self) -> None:
        spans = mine_reasons(record("csv export fails for large customer reports every night"), top_k=2)
        assert len(spans) <= 2


class TestMineCorpus:
    def test_every_record_gets_an_entry(self) -> None:
        records = [record("csv export fails", 0), record("billing double charge", 1)]
        mined = mine_corpus(records, top_k=3)
        assert set(mined) == {RecordId("r0"), RecordId("r1")}

    def test_an_empty_corpus_mines_nothing(self) -> None:
        assert mine_corpus([], top_k=3) == {}

    def test_a_single_record_still_produces_spans(self) -> None:
        # With one document, IDF is degenerate; the miner must not divide by zero
        # or return nothing for the only record it has.
        mined = mine_corpus([record("the csv export fails for large reports")], top_k=3)
        assert mined[RecordId("r0")]

    def test_ubiquitous_boilerplate_is_down_weighted(self) -> None:
        # "Sent from my iPhone" appears in every ticket, so IDF must push the
        # distinguishing word above it - otherwise every cluster is named after
        # the email signature.
        words = ["export", "invoice", "login", "search"]
        records = [record(f"sent from my iphone the {word} is broken", index) for index, word in enumerate(words)]
        mined = mine_corpus(records, top_k=1)
        for index, word in enumerate(words):
            top = mined[RecordId(f"r{index}")][0]
            assert word in top.text


class TestHelpers:
    def test_reason_text_joins_spans(self) -> None:
        spans = mine_reasons(record("csv export fails for large reports"), top_k=3)
        assert reason_text(spans)

    def test_reason_text_of_nothing_is_empty(self) -> None:
        assert reason_text(()) == ""

    def test_top_keyphrases_ranks_across_records(self) -> None:
        records = [record("csv export fails", index) for index in range(4)]
        spans = [span for value in mine_corpus(records, top_k=3).values() for span in value]
        assert top_keyphrases(spans, limit=2)

    def test_top_keyphrases_of_nothing_is_empty(self) -> None:
        assert top_keyphrases((), limit=5) == ()
