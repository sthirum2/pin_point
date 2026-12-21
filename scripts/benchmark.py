"""Run from the repository root with python -m scripts.benchmark."""
import subprocess
import sys
from statistics import median
from time import perf_counter

import torch
from sklearn.feature_extraction.text import TfidfVectorizer

from app.eval.dataset import load_labeled_set
from app.eval.metrics import mrr, ndcg_at_k, recall_at_k
from app.retrieval.embed import embed_query
from app.retrieval.index import SegmentIndex
from app.retrieval.rerank import CrossEncoderReranker


def measure(mode):
    torch.set_num_threads(4)
    index = SegmentIndex.load("data/index/real")
    labels = load_labeled_set("data/eval/queries.json")
    segments = index.segments
    print(len(segments), "segments", len(labels), "questions")
    ids = {s.id for s in segments}
    if any(not set(row["relevant_ids"]) <= ids for row in labels):
        raise ValueError("Labels and index disagree")
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform([s.text for s in segments])
    rerank = CrossEncoderReranker()

    def retrieve(query, mode, depth):
        if mode == "tfidf":
            scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
            return [segments[i].id for i in (-scores).argsort(kind="stable")[:depth]]
        hits = index.query(embed_query(query), k=depth)
        if mode == "cross":
            hits = rerank(hits, query)
        return [r.segment.id for r in hits]

    start = perf_counter()
    retrieve(labels[0]["query"], mode, 10)
    print(mode, "first ms", round(1000 * (perf_counter() - start), 2))
    print("mode depth MRR@depth MRR@5 Recall@5 nDCG@5 median_ms")
    for depth in (10, 20, 50):
        if depth > len(segments):
            print("Skipping unsupported depth", depth)
            continue
        times, full, rr, recall, ndcg = [], [], [], [], []
        for row in labels:
            start = perf_counter()
            ranked = retrieve(row["query"], mode, depth)
            times.append(1000 * (perf_counter() - start))
            relevant = row["relevant_ids"]
            full.append(mrr(relevant, ranked))
            rr.append(mrr(relevant, ranked[:5]))
            recall.append(recall_at_k(relevant, ranked, 5))
            ndcg.append(ndcg_at_k(relevant, ranked, 5))
        print(mode, depth, *(round(sum(x)/len(x), 4) for x in (full, rr, recall, ndcg)),
              round(median(times), 3))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        for name in ("tfidf", "faiss", "cross"):
            subprocess.run([sys.executable, "-m", "scripts.benchmark", name], check=True)
    elif sys.argv[1:] in (["tfidf"], ["faiss"], ["cross"]):
        measure(sys.argv[1])
    else:
        raise SystemExit("Expected tfidf, faiss or cross")
