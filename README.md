# RAG Pipeline

A retrieval-augmented-generation **evaluation** pipeline that benchmarks chunking
strategies against retrieval methods on documents (e.g., 10-K filing).
The end-to-end demo in [`pipeline.ipynb`](pipeline.ipynb); Pipeline is broken up into:
[`Ingestion/`](Ingestion/), [`Retrieval/`](Retrieval/),
[`Eval/`](Eval/), [`Generate/`](Generate/).

## Stages

1. **Parse** a PDF into text + table chunks ([`Ingestion/pdf_parser.py`](Ingestion/pdf_parser.py)).
2. **Chunk** it three ways: `sentence`, `sliding_window`, `semantic`.
3. **Generate** a synthetic QA eval set with mixed difficulty — `direct`,
   `paraphrased`, `inferential` ([`Eval/question_gen.py`](Eval/question_gen.py)).
4. **Retrieve** with four methods: `keyword` (BM25 baseline), `dense vector` (BGE + FAISS),
   `hybrid` (RRF fusion), `reranked` (LLM cross-encoder).
5. **Evaluate**: a 24-experiment grid scored on Recall@K, Precision@K, MRR, MAP,
   NDCG@K, latency ([`Eval/metrics.py`](Eval/metrics.py)).
6. **Answer**: feed the retrieved chunks + question to an LLM (Sonnet 4.6 via
   OpenRouter) for a grounded answer with source citation ([`Generate/generator.py`](Generate/generator.py)).

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"        # runtime + test/lint deps
```

Set the API key used for synthetic QA generation and the LLM reranker:

```bash
echo 'OPENROUTER_API_KEY=sk-...' > .env  
```

The demo PDF lives under `pdf_kaggle/` (gitignored — keep it locally).

## Run

```bash
jupyter lab pipeline.ipynb     
```

## Query from the CLI

```bash
python query.py                                      # interactive REPL (type questions, 'quit' to exit)
python query.py --list-indexes                       # show queryable indexes
python query.py "What were total assets in 2022?"    # retrieve + grounded LLM answer
python query.py --retrieve-only "..."                # show chunks only, skip the LLM
python query.py --index index_semantic_bge-large --method hybrid -k 8 "..."
```

Options: `--index <name|path>` (default: first available), `--method {dense,hybrid,reranked}`,
`-k/--top-k`, `--model <id>`, `--retrieve-only`, `--show-context` (print chunks *and* the answer).
Local BGE indexes need no key; API-embedding
indexes (`*text-embedding*`), answer generation, and `--method reranked` require
`OPENROUTER_API_KEY` in `.env` (generation falls back to retrieve-only if the key is absent).

### Benchmark grid

Run a combination of experiments involving chunking × embedding × retrieval

```bash
python query.py --grid                                # full 27-experiment grid
python query.py --grid --embeds bge-small,bge-large   # local-only, 18 cells, no API
python query.py --grid --reranked                     # add the LLM reranker
python query.py --grid --grid-out my_results.csv      # custom CSV output
```

The full `--grid` includes the `text-embedding-3-large` embedder, so it needs
`OPENROUTER_API_KEY`; restrict `--embeds` to the BGE models to run fully offline.

### Results

Snapshot of `python query.py --grid` — 27 experiments, 50 synthetic questions per
chunking, metrics @K=5. Ground truth is a single gold chunk per query (so `MAP ≡ MRR`
and `Precision@5 ≤ 0.2`). `ms/query` is mean retrieval latency on this machine.

| chunking | embedding | method | Recall@5 | Precision@5 | MRR | MAP | NDCG@5 | ms/query |
|---|---|---|---|---|---|---|---|---|
| sentence | bge-small | keyword | 0.580 | 0.116 | 0.483 | 0.483 | 0.507 | 7.8 |
| sentence | bge-small | dense | 0.640 | 0.128 | 0.475 | 0.475 | 0.516 | 147.6 |
| sentence | bge-small | hybrid | 0.660 | 0.132 | 0.464 | 0.464 | 0.514 | 9.5 |
| sentence | bge-large | keyword | 0.580 | 0.116 | 0.483 | 0.483 | 0.507 | 7.8 |
| sentence | bge-large | dense | 0.760 | 0.152 | 0.566 | 0.566 | 0.615 | 120.5 |
| sentence | bge-large | hybrid | 0.700 | 0.140 | 0.500 | 0.500 | 0.551 | 24.5 |
| sentence | text-embedding-3-large | keyword | 0.580 | 0.116 | 0.483 | 0.483 | 0.507 | 7.8 |
| **sentence** | **text-embedding-3-large** | **dense** | **0.840** | **0.168** | **0.670** | **0.670** | **0.713** | 413.0 |
| sentence | text-embedding-3-large | hybrid | 0.680 | 0.136 | 0.504 | 0.504 | 0.549 | 1.8 |
| window | bge-small | keyword | 0.540 | 0.108 | 0.386 | 0.386 | 0.425 | 10.4 |
| window | bge-small | dense | 0.600 | 0.120 | 0.384 | 0.384 | 0.437 | 68.4 |
| window | bge-small | hybrid | 0.540 | 0.108 | 0.392 | 0.392 | 0.430 | 9.8 |
| window | bge-large | keyword | 0.540 | 0.108 | 0.386 | 0.386 | 0.425 | 10.4 |
| window | bge-large | dense | 0.700 | 0.140 | 0.461 | 0.461 | 0.520 | 110.3 |
| window | bge-large | hybrid | 0.700 | 0.140 | 0.466 | 0.466 | 0.524 | 25.2 |
| window | text-embedding-3-large | keyword | 0.540 | 0.108 | 0.386 | 0.386 | 0.425 | 10.4 |
| window | text-embedding-3-large | dense | 0.660 | 0.132 | 0.404 | 0.404 | 0.467 | 441.2 |
| window | text-embedding-3-large | hybrid | 0.640 | 0.128 | 0.385 | 0.385 | 0.449 | 2.7 |
| semantic | bge-small | keyword | 0.400 | 0.080 | 0.302 | 0.302 | 0.327 | 7.5 |
| semantic | bge-small | dense | 0.640 | 0.128 | 0.522 | 0.522 | 0.552 | 66.9 |
| semantic | bge-small | hybrid | 0.620 | 0.124 | 0.512 | 0.512 | 0.539 | 9.0 |
| semantic | bge-large | keyword | 0.400 | 0.080 | 0.302 | 0.302 | 0.327 | 7.5 |
| semantic | bge-large | dense | 0.700 | 0.140 | 0.582 | 0.582 | 0.612 | 116.2 |
| semantic | bge-large | hybrid | 0.660 | 0.132 | 0.536 | 0.536 | 0.567 | 25.7 |
| semantic | text-embedding-3-large | keyword | 0.400 | 0.080 | 0.302 | 0.302 | 0.327 | 7.5 |
| **semantic** | **text-embedding-3-large** | **dense** | **0.840** | **0.168** | **0.666** | **0.666** | **0.710** | 414.2 |
| semantic | text-embedding-3-large | hybrid | 0.700 | 0.140 | 0.548 | 0.548 | 0.587 | 2.0 |

Takeaways:

- **Best quality:** `text-embedding-3-large` + `dense` on `sentence` or `semantic`
  chunks — **Recall@5 0.84**, NDCG@5 ~0.71 — but ~410 ms/query (an API round-trip per
  query).
- **Best offline / value:** local `bge-large` + `dense` (Recall@5 0.70–0.76) at
  ~110–120 ms — no API cost.
- `keyword` (BM25 baseline) is the floor (0.40–0.58); the embedding models clearly beat it.
- The `text-embedding-3-large` + `hybrid` rows show ~2 ms because the grid runs `dense`
  first and the API query embeddings are cached — hybrid then only pays BM25 + fusion.
  Run hybrid alone and it returns to ~400 ms.

