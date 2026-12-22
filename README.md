# Pin-Point

Search a recording by meaning and jump to the matching sentence. Pin-Point runs on one Windows computer using FastAPI, Gradio, Sentence Transformers and FAISS. The player accepts local audio or video with a corresponding trusted transcript index.

![Search results after jumping to Polaris](docs/desktop.png)

[Mobile screenshot](docs/mobile.png) · [Engineering and interview guide](docs/guide.md)

## Quick start

Use 64-bit Python 3.12, Windows PowerShell and an installed English Windows speech voice. From the repository root in PowerShell, run the first two commands only for a fresh environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:OMP_NUM_THREADS = "4"
.\.venv\Scripts\python.exe -m app.ui
```

Open [Pin-Point](http://127.0.0.1:7860) or [API docs](http://127.0.0.1:7860/docs). Stop with Ctrl+C. Set `$env:PORT="7861"` if the port is busy.

The first default launch synthesizes ten original passages with Windows System.Speech, joins the WAV clips, and builds a matched index under ignored `data/local/night`. Audio stays on your machine. The first embedding and first rerank need internet for public weights. No API keys or database are needed. After both are cached, set `$env:HF_HUB_OFFLINE="1"` for disconnected use. Windows may store extra copies of downloaded files without symlink support.

### One-minute demo

1. Select **Where is the North Star?** and click the top timestamp. Listen for the Big Dipper and Polaris. Exact times depend on the installed voice.
2. Select **How do I capture star trails?** and check the tripod excerpt. Change Results to three.
3. Enable **Rerank with cross-encoder** and repeat. Compare the order and elapsed milliseconds. The checkbox applies on the next search.
4. Open the API docs to show the candidate and display limits separately.

### Other indexes

Set environment variables before startup and restart after changes. To search the committed 20-segment wildfire interview, run

```powershell
$env:INDEX_DIR = "data/index/real"
.\.venv\Scripts\python.exe -m app.ui
```

This mode is transcript-only by default. The repository supplies no clear redistribution license for the interview audio. No remote recording is fetched. For a recording you are authorized to use, set `MEDIA_PATH` to its matching local WAV, MP3, M4A, OGG, MP4 or WebM file. Browser codec support varies. Pairing external files and timing is the operator’s responsibility. The built-in script in [app/sample.py](app/sample.py) is original demo copy and the locally synthesized waveform is excluded from Git.

To restore the default in PowerShell, run `Remove-Item Env:INDEX_DIR,Env:MEDIA_PATH -ErrorAction SilentlyContinue`. Run `.\.venv\Scripts\python.exe -m app.sample` to rebuild the sample after a voice or script change. Only load trusted local FAISS and pickle files. Pickle deserialization can execute code. A matching vector count cannot prove the transcript order or provenance. Restart after replacing any index or media files.

## Architecture

```mermaid
flowchart LR
    T[Original script] --> W[Windows speech and frame offsets]
    W --> A[Local WAV]
    W --> S[Timed excerpts]
    S --> B[MiniLM embeddings]
    B --> I[FAISS and segment metadata]
    U[Gradio browser UI] -->|POST /search| F[FastAPI]
    F --> Q[Normalized query vector]
    Q --> I
    I --> C[Candidate list]
    F -->|optional hybrid| L[Cached TF-IDF]
    L --> H[Reciprocal rank fusion]
    I --> H
    H --> C
    C -->|optional| R[Cross-encoder]
    R --> K[Top k matches]
    C -->|baseline| K
    K -->|JSON| U
    U -->|GET /media with byte ranges| A
```

The UI submits JSON such as `{"q":"Where is Polaris?","k":3,"candidates":10,"rerank":true}`. The API returns a ranked array with segment_id, start and end in seconds, speaker, text and score. Scores have different scales across modes. The question must contain 1–400 trimmed characters and 1 ≤ k ≤ 20, k ≤ candidates ≤ 50. The API defaults to 5 results and 20 candidates. The UI uses 10 candidates. GET /search remains available for compatibility. Prefer POST to keep questions out of URLs.

Invalid requests return 422. An unavailable index or inference failure returns 503. The UI waits up to 120 seconds, which does not cancel server computation. Nearest-neighbor search can return weak matches for unrelated questions. No relevance threshold has been calibrated.

Access logging is disabled in the local launcher. Set `LOG_PATH=data/logs/events.jsonl` to opt into timing, candidate depth, rank, IDs and scores. The search route omits question and transcript text. Keep logs local. Existing Git history still contains legacy evaluation logs.

### Optional hybrid retrieval

Check **Hybrid (keywords + semantic)** or include `"hybrid": true` in POST /search or `hybrid=true` on GET /search. Both flags default to false. Reranking works independently with either retrieval mode. The response schema and timestamp behavior stay the same.

Each loaded index fits its TF-IDF vocabulary and sparse matrix on the first hybrid request. A lock protects initialization. Rebuilding the index clears the lexical cache. Both retrievers return up to `candidates` passages. Each contributes 1/(60 + rank) per passage using one-based ranks. The app orders equal totals by segment ID, retains at most `candidates`, optionally reranks, then returns up to k. Hybrid scores are fusion totals unless the vocabulary is empty or the query has no known terms, in which case the dense results and scores pass through. With reranking, the returned scores come from the cross-encoder.

See the [hybrid audit](analysis/retrieval/report.md) and [previous-turn experiment](analysis/retrieval/context.md). Previous-turn scoring is available only in the offline experiment.

## Evaluation

The following run used [18 existing labeled questions](data/eval/queries.json) and all 20 wildfire segments on an Intel Core Ultra X7 358H, CPU, four Torch threads, Python 3.12.10. The stargazing sample serves as a playback demo only. Run after caching both models.

```powershell
$env:HF_HUB_OFFLINE = "1"
.\.venv\Scripts\python.exe -m scripts.benchmark
```

| Method | Depth | MRR at depth | MRR@5 | Recall@5 | nDCG@5 | Warm median ms |
|---|---:|---:|---:|---:|---:|---:|
| TF-IDF | 10 | .6435 | .6435 | .9444 | .7197 | 1.035 |
| TF-IDF | 20 | .6478 | .6435 | .9444 | .7197 | .590 |
| FAISS | 10 | .6139 | .6046 | .9444 | .6873 | 11.724 |
| FAISS | 20 | .6139 | .6046 | .9444 | .6873 | 11.473 |
| FAISS + cross-encoder | 10 | .7927 | .7778 | .8889 | .8069 | 320.465 |
| FAISS + cross-encoder | 20 | .7927 | .7778 | .8889 | .8069 | 603.617 |

**Cold first search at depth 10** took 1.77 ms for TF-IDF, 547.50 ms for FAISS and 1,079.26 ms for reranking. Each mode used a fresh process and cached weights. Timers include lazy model loads, query encoding, lookup and any reranking. They exclude interpreter startup, imports, index loading, TF-IDF fitting, downloads, HTTP and rendering. Warm times cover one pass over all 18 questions per depth. The browser reports round-trip time. Performance varies with CPU load and model versions.

Reranking placed the first relevant passage earlier on average but reduced top-five coverage. Doubling its shortlist produced the same quality and added about 283 ms to median latency. TF-IDF beat dense retrieval on MRR@5 here. Depth 50 exceeds the corpus. These results informed the UI defaults. There is no independent held-out corpus with compatible labels. The questions overlap in topic and the other example file uses unrelated IDs. Generalization remains unmeasured.

## Verification

```powershell
$tmp = Join-Path $env:TEMP ("pinpytest-" + [guid]::NewGuid())
.\.venv\Scripts\python.exe -m pytest -q --basetemp=$tmp
.\.venv\Scripts\python.exe -m pip check
```

127 automated tests passed. For optional browser verification, start the default demo, then in another shell install Playwright in the virtual environment with `.\.venv\Scripts\python.exe -m pip install playwright`. Run `.\.venv\Scripts\python.exe -m scripts.check_browser` with Microsoft Edge installed. This regenerates both screenshots. It checks real inference, seeking and playback advancement, then simulates empty responses, service failures and hostile text.

## Scope and hosting

This is a local, single-recording search demo. The web app has no upload or ingestion workflow. The separate AssemblyAI ingestion utility requires credentials only if used. A small CPU host could serve a prebuilt index and cleared recording with cached models. Windows speech generation would need to happen ahead of a Linux deployment. Review media and transcript permissions, restrict concurrency, protect logs and measure memory and cold starts before public access. No hosted instance is provisioned.
