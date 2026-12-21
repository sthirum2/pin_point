from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models import Segment
from app.retrieval import hybrid
from app.retrieval.index import SegmentIndex
from app.retrieval.loader import get_embed_fn, get_index, get_reranker

VECTOR = np.array([1, 0], dtype=np.float32)


def segment(key, start, text, score, video="a"):
    return Segment(key, video, start, start + 1, text,
                   embedding=np.array([score, 0], dtype=np.float32))


@pytest.fixture
def index():
    idx = SegmentIndex()
    idx.build([segment("z", 0, "sky", 1), segment("b", 1, "moon light", .9),
               segment("a", 2, "moon", .8)])
    return idx


def test_concurrent_first_search_and_rebuild(index, monkeypatch):
    constructor = Mock(wraps=hybrid.LexicalIndex)
    monkeypatch.setattr(hybrid, "LexicalIndex", constructor)
    with ThreadPoolExecutor(max_workers=4) as executor:
        rows = list(executor.map(lambda _: index.hybrid_query("moon", VECTOR, 2), range(8)))
    assert all(row[0].segment.id == "b" for row in rows)
    assert constructor.call_count == 1
    index.build([segment("new", 3, "moon", .4)])
    assert index.hybrid_query("moon", VECTOR, 2)[0].segment.id == "new"
    assert constructor.call_count == 2


def test_no_lexical_signal_keeps_dense_results(index):
    assert index.hybrid_query("unseen", VECTOR, 10) == index.query(VECTOR, 10)
    index.build([segment("empty", 0, "...", .4)])
    assert index.hybrid_query("moon", VECTOR, 10) == index.query(VECTOR, 10)


def test_optional_hybrid_and_rerank(index, monkeypatch):
    overrides = app.dependency_overrides
    monkeypatch.setitem(overrides, get_index, lambda: index)
    monkeypatch.setitem(overrides, get_embed_fn, lambda: lambda _: VECTOR)
    reverse = Mock(side_effect=lambda hits, q: hits[::-1])
    monkeypatch.setitem(overrides, get_reranker, lambda: reverse)
    client = TestClient(app)
    request = dict(q="moon", k=1, candidates=2)
    assert client.post("/search", json=request).json()[0]["segment_id"] == "z"
    assert index._lexical is None
    request["hybrid"] = True
    result = client.post("/search", json=request).json()
    assert result == client.get("/search", params=request).json()
    assert len(result) == 1
    assert result[0]["segment_id"] == "b"
    assert result[0]["score"] == pytest.approx(2/62)
    reverse.assert_not_called()
    result = client.post("/search", json=dict(request, rerank=True)).json()
    assert [hit.segment.id for hit in reverse.call_args.args[0]] == ["b", "a"]
    assert result[0]["segment_id"] == "a"
    assert client.post("/search", json=dict(request, hybrid="maybe")).status_code == 422


def test_concurrent_loader_shares_index(index, tmp_path, monkeypatch):
    index.save(tmp_path)
    monkeypatch.setenv("INDEX_DIR", str(tmp_path))
    with ThreadPoolExecutor(max_workers=4) as executor:
        copies = list(executor.map(lambda _: get_index(), range(8)))
    assert copies[0] is not None
    assert all(item is copies[0] for item in copies)


def test_inconsistent_files_are_unavailable(index, tmp_path, monkeypatch):
    index.save(tmp_path)
    other = tmp_path / "other"
    index.build([segment("short", 0, "moon", .6)])
    index.save(other)
    (tmp_path / "segments.pkl").write_bytes((other / "segments.pkl").read_bytes())
    monkeypatch.setenv("INDEX_DIR", str(tmp_path))
    assert get_index() is None
