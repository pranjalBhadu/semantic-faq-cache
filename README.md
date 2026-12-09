# Semantic FAQ Cache for an E-commerce Demo Store

A local semantic cache for a fictional e-commerce FAQ bot. It uses multilingual sentence embeddings to find similar questions, serves a cached FAQ answer when similarity meets the threshold, and calls a local Ollama model on a miss. No paid API is required.

## How it works

```mermaid
flowchart LR
    Q[Customer question] --> P{Personal request or data?}
    P -- Yes --> L[Ollama]
    P -- No --> E[Embed question]
    E --> C[Find nearest FAQ in Chroma]
    C --> G{Negation mismatch or similarity below 0.80?}
    G -- No --> H[Return cached answer]
    G -- Yes --> L
    L --> S{Safe to cache?}
    S -- Yes --> U[Store runtime answer for 24 hours]
    S -- No --> R[Return answer without storing]
    U --> R
```

Embeddings are normalized, so the Chroma cosine distance can be converted to cosine similarity. A cache hit requires similarity of at least **0.80** and must pass the negation guard. Expired entries are removed during lookup.

## Technology

- Python 3.11
- `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` for English and Hinglish embeddings
- Chroma for local persistent vector storage
- Ollama with `qwen3:4b` for cache misses

## Setup and run

Create and activate a virtual environment, then install the project dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Install and start Ollama, then download the model:

```bash
ollama pull qwen3:4b
```

Build the persistent FAQ index and start the interactive CLI:

```bash
PYTHONPATH=src .venv/bin/python scripts/build_chroma_index.py
PYTHONPATH=src .venv/bin/python scripts/ask_cache.py
```

The embedding model downloads the first time it is loaded. The CLI prints the cache result, similarity, source, latency, token counts, and answer. Ask a question, then try a close rewording to see whether it meets the current threshold.

## Dataset and evaluation

The project contains 30 fictional store FAQs and 100 labeled test questions: 60 English/Hinglish paraphrases and 40 questions labeled `none`. Run the offline threshold sweep with:

```bash
PYTHONPATH=src .venv/bin/python scripts/evaluate_thresholds.py
```

The evaluator uses a temporary index containing only the original FAQs. A false hit means the accepted FAQ ID differs from the expected label, including questions labeled `none`. False-hit rate below is **false hits divided by all cache hits**.

| Threshold | Hit rate | False hits | Cache hits | False-hit rate |
|---:|---:|---:|---:|---:|
| 0.50 | 57% | 16 | 57 | 28.1% |
| 0.55 | 51% | 12 | 51 | 23.5% |
| 0.60 | 38% | 7 | 38 | 18.4% |
| 0.65 | 26% | 3 | 26 | 11.5% |
| 0.70 | 19% | 2 | 19 | 10.5% |
| 0.75 | 11% | 1 | 11 | 9.1% |
| **0.80** | **5%** | **0** | **5** | **0%** |
| 0.85 | 3% | 0 | 3 | 0% |
| 0.90 | 0% | 0 | 0 | N/A |
| 0.95 | 0% | 0 | 0 | N/A |

At threshold 0.80, the measured average embedding-plus-Chroma-lookup latency was **47.50 ms**. This excludes Ollama generation. An end-to-end baseline and average-latency comparison were not measured.

## Cache behavior and hygiene

- The negation guard skips a cache hit when exactly one question contains `not`, `no`, `never`, `nahi`, or `mat`.
- Shipping, return-policy, and refund-policy FAQs expire after 24 hours when the index is rebuilt. Generated runtime answers expire 24 hours after creation.
- Recognized personal lookups and detected identifiers bypass cache lookup or storage. Detection uses simple patterns and may miss arbitrary names.
- `logs/requests.jsonl` records every request, including its question. The personal-data guard does not redact this log.

## Demo

Run `scripts/ask_cache.py` and ask questions interactively. The output shows whether each request hit Chroma or went to Ollama. Outcomes depend on the question and the 0.80 threshold; this CLI is interactive, not a scripted three-question demo.

## Performance summary

**Cache hit rate 5% on 100 test questions at threshold 0.80 with 0 false hits; LLM calls estimated down 5% (100 to 95) for this fixed test set; end-to-end average latency before/after not measured (embedding plus lookup averaged 47.50 ms).**

The LLM-call reduction is inferred from the five cache hits: each of the other 95 questions would call Ollama in the request flow. The offline evaluator does not call Ollama or save test misses.

## Interview talking points

- Semantic matching can reuse answers across rewordings; exact matching cannot.
- A false hit can return an answer to the wrong question, so threshold choice trades hit rate against false-hit risk.
- At larger scale, Redis/RedisVL could provide shared storage, TTL support, and per-tenant cache separation.
