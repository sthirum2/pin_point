import functools
import os
from collections.abc import Callable
from pathlib import Path
from threading import Lock

import numpy as np

from app.retrieval.index import SegmentIndex
from app.retrieval.rerank import CrossEncoderReranker
from app.sample import SAMPLE


def index_dir() -> Path:
    return Path(os.getenv("INDEX_DIR", str(SAMPLE))).resolve()


def media_path() -> Path | None:
    explicit = os.getenv("MEDIA_PATH")
    if explicit:
        return Path(explicit).resolve()
    if index_dir() == SAMPLE.resolve():
        return SAMPLE / "audio.wav"
    return None


_load_lock = Lock()


def get_index() -> SegmentIndex | None:
    # lru_cache alone permits duplicate loads on concurrent cold requests.
    with _load_lock:
        return _load_index(index_dir())


@functools.lru_cache(maxsize=1)
def _load_index(directory: Path) -> SegmentIndex | None:
    if not all((directory / name).is_file() for name in ("segments.pkl", "index.faiss")):
        return None
    try:
        return SegmentIndex.load(directory)
    except Exception:
        return None


def get_embed_fn() -> Callable[[str], np.ndarray]:
    """Return embed_query (deferred import keeps sentence-transformers off the import path)."""
    from app.retrieval.embed import embed_query
    return embed_query


def get_reranker() -> CrossEncoderReranker:
    """Return a CrossEncoderReranker (model loads lazily on the first score call)."""
    return CrossEncoderReranker()
