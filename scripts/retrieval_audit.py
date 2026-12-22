"""Offline wildfire ranking audit. Run from repository root."""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from app.eval.metrics import mrr, ndcg_at_k, recall_at_k

DEPTH = 10
OUT = Path("analysis/retrieval")


def fuse(lexical, dense, depth=DEPTH):
    from app.retrieval.hybrid import fused_scores, ordered_ids

    return ordered_ids(fused_scores(lexical, dense), depth)


def previous_turns(segments):
    previous = {}
    last = {}
    for segment in sorted(segments, key=lambda s: s.start):
        if segment.video_id in last:
            previous[segment.video_id, segment.id] = last[segment.video_id]
        last[segment.video_id] = segment.text
    return previous


def metrics(gold, ranked):
    assert gold and len(set(gold)) == len(gold)
    assert len(set(ranked)) == len(ranked)
    values = (mrr(gold, ranked[:5]), recall_at_k(gold, ranked, 5), ndcg_at_k(gold, ranked, 5))
    # Independent check using one-based positions of the relevant IDs.
    positions = sorted(ranked.index(g) + 1 for g in gold if g in ranked[:5])
    weights = [1 / math.log2(i + 2) for i in range(5)]
    expected = (1 / positions[0] if positions else 0, len(positions) / len(gold),
                sum(weights[p-1] for p in positions) / sum(weights[:len(gold)]))
    assert all(math.isclose(x, y) for x, y in zip(values, expected))
    return values


def main():
    import torch
    from sklearn.feature_extraction.text import TfidfVectorizer

    from app.eval.dataset import load_labeled_set
    from app.retrieval.embed import embed_query
    from app.retrieval.index import SegmentIndex
    from app.retrieval.rerank import CrossEncoderReranker

    parser = argparse.ArgumentParser()
    parser.add_argument("--passes", type=int, choices=range(1, 11), default=1)
    parser.add_argument("--context", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    index = SegmentIndex.load("data/index/real")
    labels = load_labeled_set("data/eval/queries.json")
    segments = index.segments
    ids = [s.id for s in segments]
    assert len(ids) == len(set(ids)) >= DEPTH
    assert all(set(row["relevant_ids"]) <= set(ids) for row in labels)
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(s.text for s in segments)
    rerank = CrossEncoderReranker()
    modes = ["tfidf", "faiss", "cross", "rrf", "rrf_cross"]

    if args.context:
        modes = ["cross", "context"]
        contextual = CrossEncoderReranker(previous=previous_turns(segments))

    def search(q, mode):
        if mode == "tfidf":
            scores = (matrix @ vectorizer.transform([q]).T).toarray().ravel()
            return [ids[i] for i in (-scores).argsort(kind="stable")[:DEPTH]]
        vec = embed_query(q)
        if mode in ("rrf", "rrf_cross"):
            hits = index.hybrid_query(q, vec, k=DEPTH)
        else:
            hits = index.query(vec, k=DEPTH)
        if mode in ("cross", "rrf_cross"):
            hits = rerank(hits, q)
        if mode == "context":
            hits = contextual(hits, q)
        return [hit.segment.id for hit in hits]

    for mode in modes:
        search(labels[0]["query"], mode)
    times = {mode: [] for mode in modes}
    rankings = {}
    for repeat in range(args.passes):
        for i, row in enumerate(labels):
            offset = (repeat + i) % len(modes)
            for mode in modes[offset:] + modes[:offset]:
                start = perf_counter()
                ranked = search(row["query"], mode)
                times[mode].append((perf_counter() - start) * 1000)
                assert len(ranked) == DEPTH
                assert rankings.setdefault((i, mode), ranked) == ranked
    OUT.mkdir(parents=True, exist_ok=True)
    filename = "context.csv" if args.context else "queries.csv"
    with (OUT / filename).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "query", "gold", "method", "ranked_1_to_10",
                         "RR@5", "Recall@5", "nDCG@5", "warm_ms_by_pass"])
        for i, row in enumerate(labels):
            gold = row["relevant_ids"]
            if args.context:
                assert set(rankings[i, "cross"]) == set(rankings[i, "context"])
            else:
                assert set(rankings[i, "faiss"]) == set(rankings[i, "cross"])
                assert set(rankings[i, "rrf"]) == set(rankings[i, "rrf_cross"])
            for mode in modes:
                ranked = rankings[i, mode]
                writer.writerow([i+1, row["query"], " ".join(gold), mode, " ".join(ranked),
                                 *metrics(gold, ranked), " ".join(f"{x:.4f}" for x in times[mode][i::len(labels)])])
    for mode in modes:
        values = [metrics(row["relevant_ids"], rankings[i, mode]) for i, row in enumerate(labels)]
        latency = sorted(times[mode])
        print(mode, *(round(mean(v), 4) for v in zip(*values)),
              round(median(latency), 3), round(latency[math.ceil(.95 * len(latency))-1], 3))


if __name__ == "__main__":
    main()
