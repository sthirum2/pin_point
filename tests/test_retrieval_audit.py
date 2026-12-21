import math
from unittest.mock import Mock

import pytest

from app.models import SearchResult, Segment
from app.retrieval.rerank import CrossEncoderReranker
from scripts.retrieval_audit import fuse, metrics, previous_turns


def test_shared_result_beats_single_source_leaders():
    assert fuse(["x", "z"], ["y", "z"], depth=2) == ["z", "x"]


def test_fusion_uses_reciprocal_positions():
    # Rank pairs (1,4) and (2,3) have equal sums, but the first wins RRF.
    assert fuse(["z", "a"], ["x", "y", "a", "z"])[:2] == ["z", "a"]


def test_fusion_is_symmetric_and_ties_are_deterministic():
    assert fuse(["b", "a"], ["a", "b"]) == fuse(["a", "b"], ["b", "a"]) == ["a", "b"]


def test_fusion_empty_and_duplicate_inputs():
    assert fuse([], []) == []
    assert fuse(["z", "z", "a"], []) == ["z", "a"]
    assert fuse(["z", "z"], ["a"]) == ["a", "z"]


def test_two_labels_with_one_outside_cutoff():
    actual = metrics(["b", "f"], list("abcdef"))
    discount = 1 / math.log2(3)
    assert actual == pytest.approx((0.5, 0.5, discount / (1 + discount)))


def test_rank_six_gets_no_credit():
    assert metrics(["f"], list("abcdef")) == (0, 0, 0)


def test_context_uses_recording_order_and_preserves_originals():
    before = Segment("first", "a", 0, 1, "question")
    other = Segment("other", "b", 1, 2, "unrelated")
    answer = Segment("second", "a", 2, 3, "answer")
    previous = previous_turns([answer, other, before])
    assert previous == {("a", "second"): "question"}
    scorer = Mock(return_value=[0.1, 0.9])
    model = CrossEncoderReranker(scorer=scorer, previous=previous)
    hits = [SearchResult(other, 1), SearchResult(answer, 0)]
    ranked = model(hits, "query")
    scorer.assert_called_once_with([("query", "unrelated"), ("query", "question\nanswer")])
    assert ranked[0].segment is answer
    assert (answer.id, answer.text, answer.start, answer.end) == ("second", "answer", 2, 3)
    assert hits[1].score == 0
