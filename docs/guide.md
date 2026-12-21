# Explaining Pin-Point in an interview

## A short introduction

“I built a local search tool that takes a question, ranks timestamped transcript excerpts and plays the recording at the selected moment. I compared lexical matching, dense retrieval and a second ranking model on the same labeled questions. The second model improved first-hit ranking but cost latency and sometimes pushed a relevant passage outside the first five. I kept it optional.”

Be precise about the inputs. The model searches speech represented as text. It cannot identify an unspoken visual event or recognize a melody.

## Trace one question through the code

1. **Build once.** [sample.py](../app/sample.py) synthesizes each passage separately. If 653,741 sample frames precede a passage at 22,050 frames per second, its start is about 29.65 seconds. Counting frames avoids the drift caused by guessing speech speed. The sample's passage boundaries are known by construction. Real recordings need aligned transcription.
2. **Represent meaning.** [embed.py](../app/retrieval/embed.py) maps each passage to a 384-dimensional vector with all-MiniLM-L6-v2. Queries use the same model. Changing models requires rebuilding the index even if the output dimension stays the same.
3. **Find candidates.** [index.py](../app/retrieval/index.py) uses FAISS IndexFlatIP. For unit vectors, the dot product equals cosine similarity. The index scans all vectors exactly. Its vector storage is roughly N × 384 × 4 bytes, excluding metadata and duplicate vectors in the pickle. Twenty passages need only about 30 KiB of raw vectors. Approximate indexing would introduce tuning and recall tradeoffs with little benefit here.
4. **Rerank optionally.** [rerank.py](../app/retrieval/rerank.py) passes each question and candidate together through cross-encoder/ms-marco-MiniLM-L-6-v2. Joint attention can distinguish a question from its answer. It also requires fresh pairwise inference for every candidate. A passage outside the shortlist cannot be recovered. A cross-encoder score is not a cosine similarity or a calibrated probability.
5. **Return results.** [main.py](../app/main.py) validates inputs, retrieves the shortlist, optionally reorders it and only then slices to k. With three displayed results and ten candidates, candidate nine can move to first. Reranking just the displayed three would make that impossible. The GET and POST paths share this implementation. Hybrid mode also searches a cached TF-IDF matrix and combines the lexical and dense shortlists using reciprocal rank fusion before optional reranking. See the [context experiment](../analysis/retrieval/context.md) for why scoring a previous turn can make a timestamp less useful.
6. **Play.** [ui.py](../app/ui.py) mounts Gradio on the API process. [search.js](../app/web/search.js) submits JSON directly from the browser. A click sets currentTime to the full floating-point start and calls play during the user gesture. The shorter clock label is for display. FastAPI serves byte ranges so browsers can request a section of the file. Gradio supplies the page and client lifecycle while native controls expose exact playback state. A separate JavaScript build and another server would add little here.

## Explain the experiment

[benchmark.py](../scripts/benchmark.py) reuses the same committed labels and corpus for every method. It fits word TF-IDF on the corpus and ranks by normalized sparse dot products. This is a useful control when questions share exact words with the transcript. FAISS is the vector search engine. The encoder supplies the semantics.

Consider a question with two relevant passages, ranked second and sixth.

- **Reciprocal rank** is 1/2. MRR averages that value over questions. A miss within the chosen cutoff contributes zero.
- **Recall@5** is 1/2 because only one of the two relevant passages made the first five.
- **nDCG@5** rewards early relevant hits. Binary gain at rank two contributes 1/log₂(3). Divide by the ideal gain at ranks one and two to obtain about 0.387.

Report MRR@5 for a fixed display cutoff. MRR at depth also credits later matches. Keep the cutoff fixed when changing shortlist depth. The 18 existing questions are a development benchmark. The 202 historical log rows include synthetic test queries, lack independent judgments and mix settings. They cannot establish user activity or quality improvement. The 127 tests exercise software behavior.

For a concrete example, ask “What weather systems are channeling the smoke?” on the wildfire index at depth ten. In the verified run, FAISS returned wildfires_0 first and reranking promoted the labeled wildfires_3 at 37.149 seconds. This illustrates an individual success. Use the aggregate Recall@5 to discuss failures too.

For a stronger study, collect independently labeled questions over several authorized recordings, split by recording before selecting settings, adjudicate ambiguous labels and freeze the holdout. Repeat latency runs under controlled load and report distributions. Do not retrospectively label part of the inspected set as unseen.

## Reliability and tradeoffs

| Concern | Design and evidence |
|---|---|
| Drift between media and text | The default build uses the same utterances for audio and metadata. External indexes have no implicit audio. Explicit pairings still require operator verification. |
| Injection | The browser assigns textContent for transcript and speaker data. The Edge test submits an image tag as text and checks that no image element appears. |
| Sensitive queries | POST keeps questions out of URLs. The launcher disables access logs. Opt-in search telemetry omits raw input. A reverse proxy would need its own review. |
| Slow first request | The models load lazily and stay cached in process. The UI disables duplicate submissions, shows progress and bounds the client wait. Server work can continue after a timeout. |
| Broken models or index | Check INDEX_DIR, trusted index files, model availability and embedding dimensions. Restart after replacing files because the loader caches the index. A health response only confirms the process is alive. |
| Reproducibility | Direct dependencies are pinned. Transitive dependencies, model revisions and Windows voices can change. A stricter release would lock them and checksum all artifacts. |
| Browser testing | [check_browser.py](../scripts/check_browser.py) checks a real nonzero seek and advancing media clock with reranking off and on. It cannot establish audible speaker quality or cross-browser codec support. |

## Code review map

- [Loader](../app/retrieval/loader.py), [telemetry](../app/telemetry.py), requirements and ignore rules control configuration and local artifacts.
- [HTML](../app/web/search.html), [CSS](../app/web/search.css) and JavaScript implement the responsive interface. Desktop and mobile captures are in this directory.
- [Evaluation core](../app/eval/run_eval.py) and [CLI](../scripts/run_eval.py) keep scoring cutoff separate from the shortlist. Use the benchmark module for the full comparison.
- [Contract tests](../tests/test_contract.py) exercise validation, privacy, failures and range requests. [Depth tests](../tests/test_depth.py) show why slicing order changes the result.
