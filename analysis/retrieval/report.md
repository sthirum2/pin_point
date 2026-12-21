# Pin-Point retrieval audit

**Exploratory · feature/portfolio-search · 5591a97.** Keep the current application defaults pending independent validation. Equal-weight reciprocal rank fusion (RRF) is the strongest low-latency experiment. It costs about 0.76 ms extra at the median versus FAISS and preserved top-five coverage. A cross-encoder wins on first-hit ranking but loses a question and costs about 23 times the median of fusion. Combining both adds complexity with no measured top-five benefit over dense reranking.

## Results

|Method|Depth|MRR@5|Recall@5|nDCG@5|Warm median ms|Warm p95 ms|
|---|---:|---:|---:|---:|---:|---:|
|TF-IDF|10|.6435|.9444|.7197|1.354|1.814|
|FAISS|10|.6046|.9444|.6873|12.798|15.922|
|FAISS + cross|10|.7778|.8889|.8069|315.055|326.754|
|RRF|10 per source → 10|.7083|.9444|.7693|13.553|16.555|
|RRF + cross|10 per source → 10|.7778|.8889|.8069|316.443|327.175|

The existing benchmark independently reproduced the first three quality rows at both 10 and 20. All timings above come from the interleaved five-method experiment. [Download per-question rankings, metrics and timings](queries.csv). The CSV contains 90 rows with original IDs and all ten ranked passages per method.

## Positions of labeled passages

Positions follow label order. A dash means absent from the ten candidates. Positions 6–10 receive no credit. T = TF-IDF, F = FAISS, C = cross-encoder, R = fusion.

|Q|Question|Gold suffix|T|F|F+C|R|R+C|
|---|---|---|---|---|---|---|---|
|1|why is smoke from Canadian wildfires reaching the US|3|1|1|2|1|2|
|2|what weather systems are channeling the smoke|3|2|3|1|2|1|
|3|what makes the air quality harmful|5|–|6|8|8|8|
|4|what is particulate matter|5|3|5|1|4|1|
|5|how does air pollution affect the lungs and brain|5|3|5|2|2|2|
|6|how concentrated is the particulate matter compared to normal|7|2|1|1|1|1|
|7|who is most vulnerable to poor air quality|8 9|1, 2|2, 1|2, 1|1, 2|2, 1|
|8|are children at risk from wildfire smoke|9|2|5|7|2|6|
|9|are elderly people more at risk from air pollution|9|1|1|1|1|1|
|10|will the air quality get worse|11|3|2|1|1|1|
|11|which areas have the highest smoke concentrations|11|1|1|1|1|1|
|12|how long will the wildfire smoke last|15|4|1|1|1|1|
|13|what will cause the smoke to move away from the region|15|1|2|1|2|1|
|14|will climate change cause more wildfires in the future|17|2|2|2|2|2|
|15|is wildfire smoke a new problem for the eastern US|17|1|5|1|2|1|
|16|who is the professor being interviewed|0|3|4|2|2|2|
|17|what university is the professor from|0 18|1, 2|2, 1|2, 1|1, 2|2, 1|
|18|why are cities canceling outdoor activities|8|1|1|1|1|1|

Fusion improved RR@5 and nDCG@5 over FAISS on Q2, Q4, Q5, Q8, Q10, Q15 and Q16 with no losses at five. It did push S5 on Q3 from sixth to eighth. Against TF-IDF, fusion lost ground on Q4 (third to fourth) and also lost ground on Q13 and Q15, while improving Q5, Q6, Q10, Q12 and Q16. Adding the cross-encoder to fusion improved Q2, Q4, Q13 and Q15, hurt Q1 and Q8, and tied elsewhere. Q8 fell from second to sixth. The two cross-encoder variants agree on every query's three metrics, even though some ranked lists differ.

## Why the scores moved

Q numbers follow [the original label file](../../data/eval/queries.json). S numbers abbreviate wildfires_ IDs in the [timestamped transcript](../../data/eval/segments.txt). Ranks start at 1. The comparison below is FAISS → FAISS plus cross-encoder. All changes in reciprocal rank and nDCG have the same direction on this dataset.

| Question | Gold rank | Passage evidence |
|---|---|---|
| Q1 · Why Canadian smoke reaches the US | S3 1→2 | S0 describes US alerts and Canadian fires. S3 explains the weather systems carrying smoke through Pennsylvania. The introduction displaced the cause. |
| Q2 · Weather systems | S3 3→1 | S15 discusses changing weather moving smoke out. S3 explicitly describes channeling it in. |
| Q4 · What particulate matter is | S5 5→1 | S7 quantifies concentrations. S5 defines microscopic particles smaller than a hair. |
| Q5 · Lungs and brain | S5 5→2 | S9 discusses conditions aggravated by pollution and stayed first. S5 explicitly mentions lungs and neurological effects and passed S7, S11 and S4. |
| Q8 · Children at risk | S9 5→7 | S0 introduces smoke alerts. S3 discusses transport. Neither explains susceptibility. S9 names children and developing bodies. S3 and S13 entered the top five while S9 and S15 left it. |
| Q10 · Will air quality worsen | S11 2→1 | S7 gives current readings. S11 discusses regional variation over coming days. The more direct forecast in S13 is unlabeled. |
| Q13 · Smoke moving away | S15 2→1 | S11 describes changing concentrations. S15 supplies the mechanism, a shift in weather patterns. |
| Q15 · New problem in the East | S17 5→1 | S2 asks why so many people are affected. S17 contrasts the Western US with the newly affected East. |
| Q16 · Professor's identity | S0 4→2 | S18 still wins. Both the introduction and farewell name the interviewee. Only the introduction receives credit. |

**RR@5 and nDCG@5** rose on Q2, Q4, Q5, Q10, Q13, Q15 and Q16, fell on Q1 and Q8, and tied on Q3, Q6, Q7, Q9, Q11, Q12, Q14, Q17 and Q18. **Recall@5** fell only on Q8 and never rose. The loss of one single-label question costs 1/18 in mean recall. A move from fifth to first can add 0.8 to reciprocal rank without changing recall at all.

## Failure attribution and annotation review

- **Candidate availability.** FAISS supplied all 20 labeled query–passage pairs at ten. TF-IDF omitted S5 on Q3. Its lexical neighbors S4 and S6 ask about harm. S5 starts with “It is. It is.” and only makes sense as an answer in context. FAISS had S5 sixth, then the cross-encoder demoted it to eighth. Both get zero at five. The full-depth benchmark also missed it at five.
- **Ranking error.** Q8 lost a present candidate. S9 contains “children” and “poor air quality” but no explicit wildfire reference. S8 supplies the outdoor-activity and vulnerability context. This is a plausible reason to test adjacent turns, not evidence of what the model attended to.
- **Question versus answer.** Q7 labels both the host question S8 and answer S9. Q14 labels S17 alone while S16, the matching question, wins. Q18 labels S8 for why cities cancel activities even though it describes a cancellation and asks who is vulnerable. S9 provides only an indirect rationale. Define whether a user wants an answer or the start of an exchange before collecting more labels.
- **Alternative answers.** Q10's S13 explicitly says concentrations are unlikely to go much higher unless more fires start. S11 is relevant but incomplete. Q16 omits S18 despite its name and title. Q17 accepts both S0 and S18 for university affiliation. The transcript spells the surname differently in the two turns. Q1 and Q2 also have partial support in S15. None of these judgments changed the evaluation.
- **Next controlled test.** Compare isolated passages with previous-turn context for scoring, retaining the original seek ID. Collect independent judgments for answers and exchange starts across new recordings before selecting a default. Avoid merging turns and silently crediting a different timestamp.

## Protocol and verification

From the repository root with both models cached, run

```powershell
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m scripts.benchmark
.\.venv\Scripts\python.exe -m scripts.retrieval_audit --passes 5
```

- Same 18 questions in file order, 20 passages, four Torch CPU threads, normalized MiniLM query vectors, same saved FAISS index and same cross-encoder as the app. TF-IDF fits only transcript text with the benchmark defaults and stable source order for ties. RRF sums 1/(60 + one-based rank) over the two top tens, missing contribution zero, exact ties ordered by string ID. No weights were tuned. Both rerankers score exactly ten passages and replace the input ranking.
- One untimed first-question warm-up per method. Five passes rotate method order per question so every method runs in every position. No reuse of query vectors or cross-encoder scores. Timers include query processing, ranking and ID extraction, excluding index and model setup, HTTP, file writes and metrics. Each p95 is the 86th sorted time among 90 calls. These repeated measurements capture local variability, not 90 independent questions or production load.
- Checked distinct IDs, label membership, stable repeated rankings and preservation of candidate sets through reranking. Independently recomputed each metric from labeled positions. RR@5 uses the first hit or zero. Recall divides hits by the number of labels for that question. Binary nDCG uses 1/log2(rank+1) discounted against an ideal top five. All averages weight questions equally. Q7 and Q17 both retain both labels in the first two positions. The existing mrr helper computes one reciprocal rank over its supplied list, so the explicit slice to five matters.
- [Audit code](../../scripts/retrieval_audit.py) and [focused tests](../../tests/test_retrieval_audit.py). The original 115 tests plus six new checks passed. The original audit left labels and application defaults intact. Hybrid retrieval subsequently became an opt-in mode. One interview with overlapping questions offers limited evidence for generalization.
