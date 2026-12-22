from collections.abc import Callable
from time import perf_counter
from typing import Annotated

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.retrieval.index import SegmentIndex
from app.retrieval.loader import get_embed_fn, get_index, get_reranker, media_path
from app.retrieval.rerank import CrossEncoderReranker
from app.telemetry import log_retrieval

app = FastAPI(title="Video Search API")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


class SearchRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    q: str = Field(min_length=1, max_length=400)
    k: int = Field(default=5, ge=1, le=20)
    candidates: int = Field(default=20, ge=1, le=50)
    rerank: bool = False
    hybrid: bool = False

    @model_validator(mode="after")
    def validate_depth(self):
        if self.k > self.candidates:
            raise ValueError("Shortlist must cover the displayed results")
        return self


class Match(BaseModel):
    segment_id: str
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(ge=0, allow_inf_nan=False)
    speaker: str | None
    text: str
    score: float = Field(allow_inf_nan=False)


@app.get("/media")
def media():
    path = media_path()
    if not path or not path.is_file() or path.suffix.lower() not in {
        ".wav", ".mp3", ".m4a", ".mp4", ".webm", ".ogg"
    }:
        raise HTTPException(404, "Recording unavailable")
    return FileResponse(path)


@app.post("/search")
def retrieve(
    request: SearchRequest,
    index: SegmentIndex | None = Depends(get_index),
    embed_fn: Callable[[str], np.ndarray] = Depends(get_embed_fn),
    reranker: CrossEncoderReranker = Depends(get_reranker),
) -> list[Match]:
    if index is None:
        raise HTTPException(503, "Index unavailable. Check INDEX_DIR and restart.")
    started = perf_counter()
    try:
        vec = embed_fn(request.q)
        if request.hybrid:
            results = index.hybrid_query(request.q, vec, k=request.candidates)
        else:
            results = index.query(vec, k=request.candidates)
        if request.rerank:
            results = reranker(results, request.q)
        results = results[:request.k]
        matches = [
            Match(segment_id=r.segment.id, start=r.segment.start, end=r.segment.end,
                  speaker=r.segment.metadata.get("speaker"), text=r.segment.text, score=r.score)
            for r in results
        ]
    except Exception as exc:
        raise HTTPException(503, "Search unavailable. Check the models and index.") from exc
    log_retrieval(None, results, request.rerank, request.k,
                  elapsed_ms=round((perf_counter() - started) * 1000, 2),
                  candidates=request.candidates, hybrid=request.hybrid)
    return matches


@app.get("/search")
def search(
    params: Annotated[SearchRequest, Query()],
    index: SegmentIndex | None = Depends(get_index),
    embed_fn: Callable[[str], np.ndarray] = Depends(get_embed_fn),
    reranker: CrossEncoderReranker = Depends(get_reranker),
) -> list[Match]:
    return retrieve(params, index, embed_fn, reranker)
