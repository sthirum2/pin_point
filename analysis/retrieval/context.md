# Does one previous utterance help search?

**Keep the original cross-encoder in the app.** Adding one turn recovered both missing top-five answers, including the children's vulnerability passage. It also displaced useful answers from first place and sometimes pointed playback just past the answer.

| Scoring input | MRR@5 | Recall@5 | nDCG@5 | Median ms | p95 ms |
|---|---:|---:|---:|---:|---:|
| Current utterance | .7778 | .8889 | .8069 | 155.064 | 166.329 |
| Previous + current | .6778 | 1.0000 | .7607 | 212.303 | 224.198 |

Median latency rose by 57.239 ms (36.9%) and p95 by 57.869 ms (34.8%). Compare timings within this paired run only. CPU load and power state can change substantially between runs.

## What changed

For Q8, “are children at risk from wildfire smoke”, the expert's answer **wildfires_9** rose from seventh to fifth. The host's preceding question mentions keeping children indoors. The returned excerpt still starts at 137.555 seconds on the answer, with its original text and ID. A three-result display still misses it. In the [separate hybrid audit](report.md), fusion without reranking placed it second.

[Per-query IDs, metrics and four times for each method](context.csv) · [Transcript](../../data/eval/segments.txt)

| Top-five RR and nDCG | Query numbers and first relevant positions |
|---|---|
| Improved | Q3 harmful air 8→3, Q5 lungs and brain 2→1, Q8 children 7→5, Q14 climate 2→1 |
| Regressed | Q1 Canadian smoke 2→3, Q2 weather systems 1→2, Q4 particulate matter 1→2, Q10 worsening air 1→2, Q13 smoke moving away 1→3, Q17 university 1→2, Q18 cancellations 1→2 |
| Unchanged | Q6, Q7, Q9, Q11, Q12, Q15, Q16 |

Recall improved on Q3 and Q8 only. Both labels for Q17 remained visible but slipped from ranks 1 and 2 to 2 and 4. On Q2 the passage explaining weather systems (S3) now precedes the winning passage about harmful haze (S4). On Q13 the answer about shifting winds (S15) precedes the winning climate question (S16). On Q17 the winning passage is S19, “Thank you for having me.” The university is in S18. The same unhelpful S19 wins Q16 even though the measured first relevant rank stays at two. These examples suggest that attributing a combined score to the later timestamp can mislead listeners.

## Reproduction and limits

From the repository root with both models cached, run

```powershell
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m scripts.retrieval_audit --context --passes 4
```

Each variant uses the original 18 questions, 20 wildfire passages, identical ten FAISS candidates, cutoff five and the same cross-encoder. The script orders all segments by start time and keeps the last utterance per recording ID, independent of candidate membership. It prepends that text and a newline to the current passage only for scoring. The first turn stays unchanged. No query-specific rules, parameter search or label edits were used.

One warm-up per method, four CPU threads and four alternating passes give 72 warm calls per method. Each call includes embedding, retrieval, scoring and ID extraction. Median and nearest-rank p95 exclude downloads, setup, network and rendering. Candidate sets and repeated rankings were checked. Repeats measure timing variation. They add no new judgments. The same small interview motivated and evaluated this idea. Longer inputs can also hit the model's token limit on other recordings. Independent recordings and playback-level judgments would be needed before changing the default.
