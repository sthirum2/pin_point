import pickle
from pathlib import Path
from threading import RLock

import faiss
import numpy as np

from app.models import Segment, SearchResult

_INDEX_FILE = "index.faiss"
_SEGMENTS_FILE = "segments.pkl"


class SegmentIndex:
    """FAISS IndexFlatIP (inner-product / cosine on normalized vectors) over Segments."""

    def __init__(self) -> None:
        self._index: faiss.IndexFlatIP | None = None
        self._segments: list[Segment] = []
        self._lexical = None
        self._lock = RLock()

    # ── build ────────────────────────────────────────────────────────────────

    def build(self, segments: list[Segment]) -> None:
        """Populate the index from a list of already-embedded Segments."""
        if not segments:
            raise ValueError("Cannot build index from an empty segment list.")
        matrix = np.stack([s.embedding for s in segments]).astype(np.float32)
        dim = matrix.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(matrix)
        with self._lock:
            self._index = index
            self._segments = list(segments)
            self._lexical = None

    def hybrid_query(self, text: str, query_vec: np.ndarray, k: int) -> list[SearchResult]:
        """Fit once per index, including when first requests arrive together."""
        with self._lock:
            hits = self.query(query_vec, k)
            if not hits:
                return []
            if self._lexical is None:
                from app.retrieval.hybrid import LexicalIndex

                self._lexical = LexicalIndex(self._segments)
            lexical = self._lexical
        return lexical.combine(text, hits, k)

    @property
    def segments(self) -> list[Segment]:
        """Return a copy of the indexed segments in build order."""
        return list(self._segments)

    # ── query ────────────────────────────────────────────────────────────────

    def query(self, query_vec: np.ndarray, k: int = 10) -> list[SearchResult]:
        """Return the top-k segments by cosine similarity (descending score)."""
        with self._lock:
            index, segments = self._index, self._segments
        if index is None or index.ntotal == 0:
            return []
        k = min(k, index.ntotal)
        vec = query_vec.reshape(1, -1).astype(np.float32)
        scores, indices = index.search(vec, k)
        return [
            SearchResult(segment=segments[idx], score=float(scores[0][rank]), rank=rank)
            for rank, idx in enumerate(indices[0])
            if idx >= 0
        ]

    # ── persistence ──────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Persist the index and segment list to a directory."""
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        with self._lock:
            index, segments = self._index, self._segments
        if index is not None:
            faiss.write_index(index, str(p / _INDEX_FILE))
        with open(p / _SEGMENTS_FILE, "wb") as f:
            pickle.dump(segments, f)

    @classmethod
    def load(cls, path: str | Path) -> "SegmentIndex":
        """Restore a previously saved SegmentIndex from a directory."""
        p = Path(path)
        obj = cls()
        index_path = p / _INDEX_FILE
        if index_path.exists():
            obj._index = faiss.read_index(str(index_path))
        with open(p / _SEGMENTS_FILE, "rb") as f:
            obj._segments = pickle.load(f)
        if obj._index is not None and obj._index.ntotal != len(obj._segments):
            raise ValueError("FAISS vector count does not match segment count")
        return obj
