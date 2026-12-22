from unittest.mock import Mock

import pytest

from app.eval.run_eval import evaluate
from app.models import SearchResult, Segment


def test_rerank_before_cutoff():
    index = Mock()
    index.query.return_value = [
        SearchResult(Segment(str(i), "v", i, i+1, "text"), 1, i)
        for i in range(10)
    ]
    args = (index, [{"query": "q", "relevant_ids": ["9"]}], lambda _: 1)
    assert evaluate(*args, (5,), candidates=10)["mrr"] == 0
    assert evaluate(*args, (5,), lambda rows, _: rows[::-1], 10)["mrr"] == 1
    index.query.assert_called_with(1, k=10)
    with pytest.raises(ValueError):
        evaluate(*args, (5,), candidates=4)
