import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models import SearchResult, Segment
from app.retrieval.loader import get_embed_fn, get_index, get_reranker, media_path
from app.sample import SAMPLE


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setitem(app.dependency_overrides, get_index, lambda: None)
    return TestClient(app)


@pytest.mark.parametrize("fields", [
    {"q": "  "}, {"q": "x"*401}, {"k": 0}, {"k": 21}, {"candidates": 51},
    {"k": 4, "candidates": 3}, {"unknown": True},
])
def test_bounds(client, fields):
    data = {"q": "hello", **fields}
    assert client.post("/search", json=data).status_code == 422
    assert client.get("/search", params=data).status_code == 422


def test_configuration(client, monkeypatch, tmp_path):
    monkeypatch.delenv("INDEX_DIR", raising=False)
    monkeypatch.delenv("MEDIA_PATH", raising=False)
    assert media_path() == SAMPLE / "audio.wav"
    monkeypatch.setenv("INDEX_DIR", str(tmp_path))
    assert media_path() is None
    assert client.get("/media").status_code == 404
    assert client.post("/search", json={"q": "hello"}).status_code == 503
    media = tmp_path / "audio.wav"
    media.write_bytes(b"abcdef")
    monkeypatch.setenv("MEDIA_PATH", str(media))
    assert client.get("/media", headers={"Range": "bytes=2-3"}).content == b"cd"


def test_model_failure(client, monkeypatch):
    def fail(_):
        raise RuntimeError("sensitive detail")

    monkeypatch.setitem(app.dependency_overrides, get_index, lambda: object())
    monkeypatch.setitem(app.dependency_overrides, get_embed_fn, lambda: fail)
    response = client.post("/search", json={"q": "hello"})
    assert response.status_code == 503
    assert "sensitive" not in response.text


def test_shortlist_and_private_log(client, monkeypatch, tmp_path):
    log = tmp_path / "events.jsonl"
    monkeypatch.setenv("LOG_PATH", str(log))
    index = Mock()
    index.query.return_value = [
        SearchResult(Segment(str(i), "v", i, i+1, "private passage"), 0.5)
        for i in range(3)
    ]
    overrides = app.dependency_overrides
    monkeypatch.setitem(overrides, get_index, lambda: index)
    monkeypatch.setitem(overrides, get_embed_fn, lambda: lambda q: q)
    monkeypatch.setitem(overrides, get_reranker, lambda: lambda rows, _: rows[::-1])
    response = client.post("/search", json={
        "q": " private question ", "k": 1, "candidates": 3, "rerank": True
    })
    index.query.assert_called_once_with("private question", k=3)
    assert [hit["segment_id"] for hit in response.json()] == ["2"]
    raw = log.read_text()
    assert "private" not in raw
    assert json.loads(raw)["elapsed_ms"] >= 0
