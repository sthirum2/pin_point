"""Lexical retrieval and reciprocal rank fusion for one loaded index."""
from sklearn.feature_extraction.text import TfidfVectorizer

from app.models import SearchResult, Segment


def fused_scores(lexical: list[str], dense: list[str]) -> dict[str, float]:
    scores = {}
    for ranking in (lexical, dense):
        for position, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] = scores.get(key, 0.0) + 1 / (60 + position)
    return scores


def ordered_ids(scores: dict[str, float], depth: int) -> list[str]:
    return sorted(scores, key=lambda key: (-scores[key], key))[:depth]


class LexicalIndex:
    def __init__(self, segments: list[Segment]):
        self.ids = [s.id for s in segments]
        self.by_id = {s.id: s for s in segments}
        if len(self.ids) != len(self.by_id):
            raise ValueError("Fusion requires unique segment IDs")
        self.vectorizer = TfidfVectorizer()
        try:
            self.matrix = self.vectorizer.fit_transform(s.text for s in segments)
        except ValueError as exc:
            if "empty vocabulary" not in str(exc):
                raise
            self.matrix = None

    def combine(self, query: str, hits: list[SearchResult], depth: int) -> list[SearchResult]:
        if self.matrix is None:
            return hits
        vector = self.vectorizer.transform([query])
        if not vector.nnz:
            return hits
        similarities = (self.matrix @ vector.T).toarray().ravel()
        lexical = [self.ids[i] for i in (-similarities).argsort(kind="stable")[:depth]]
        scores = fused_scores(lexical, [hit.segment.id for hit in hits])
        return [SearchResult(self.by_id[key], scores[key], rank)
                for rank, key in enumerate(ordered_ids(scores, depth))]
