"""CLI to query the RAG pipeline against a prebuilt index.

Loads a saved FAISS index, retrieves the top-k chunks for a question, and (unless
--retrieve-only) generates a grounded answer via OpenRouter. Rich progress bars and
logging show live status for each stage.

Examples:
    python query.py "What were total assets in 2022?"
    python query.py --index index_semantic_bge-large --method hybrid -k 8 "..."
    python query.py --retrieve-only "..."        # show chunks, skip the LLM answer
    python query.py                               # interactive REPL
    python query.py --list-indexes
    python query.py --grid                        # 27-experiment benchmark grid
    python query.py --grid --embeds bge-small,bge-large   # local-only (18 cells)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for sub in (".", "Ingestion", "Retrieval", "Eval", "Generate"):
    p = str(ROOT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from dotenv import load_dotenv
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

console = Console()
logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    datefmt="[%X]",
    handlers=[RichHandler(console=console, show_path=False, rich_tracebacks=True)],
)
log = logging.getLogger("rag")

DEFAULT_MODEL = "anthropic/claude-sonnet-4-6"
API_INDEX_MARKER = "text-embedding"

GRID_EMBEDS = ["bge-small", "bge-large", "text-embedding-3-large"]
GRID_CHUNKS = ["sentence", "window", "semantic"]
STRATEGY_TO_CHUNK = {
    "sentence_chunks": "sentence",
    "sliding_window_chunks": "window",
    "semantic_chunks": "semantic",
}


def available_indexes() -> list[Path]:
    """Saved index directories (those containing an index.faiss)."""
    return sorted(p for p in ROOT.glob("index_*") if (p / "index.faiss").exists())


def list_indexes() -> None:
    import json

    rows = available_indexes()
    if not rows:
        console.print("[yellow]No saved indexes found (expected index_*/ dirs).[/yellow]")
        return
    table = Table(title="Available indexes", header_style="bold cyan")
    table.add_column("Index")
    table.add_column("Embedder")
    table.add_column("Model")
    table.add_column("Chunks", justify="right")
    for d in rows:
        meta = json.loads((d / "meta.json").read_text())
        embedder = "api" if API_INDEX_MARKER in d.name else "local"
        table.add_row(d.name, embedder, meta.get("model_name", "?"), str(len(meta.get("chunks", []))))
    console.print(table)


def make_client():
    """OpenRouter (OpenAI-compatible) client from OPENROUTER_API_KEY."""
    from openai import OpenAI

    load_dotenv(ROOT / ".env")
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY not set (put it in RAG/.env).")
    return OpenAI(base_url="https://openrouter.ai/api/v1", api_key=key)


def resolve_index(name: str | None) -> Path:
    """Map an index name/path to a directory, defaulting to the first available."""
    indexes = available_indexes()
    if name is None:
        if not indexes:
            raise SystemExit("No saved indexes found. Run the pipeline notebook to build one.")
        return indexes[0]
    cand = ROOT / name
    if (cand / "index.faiss").exists():
        return cand
    if Path(name).exists():
        return Path(name)
    raise SystemExit(f"Index {name!r} not found. Try --list-indexes.")


def load_base_retriever(index_dir: Path, client):
    """Load the dense retriever backing this index (local BGE or API embeddings)."""
    if API_INDEX_MARKER in index_dir.name:
        from api_embedding_retriever import APIEmbeddingRetriever

        if client is None:
            raise SystemExit("This index needs an API embedder; OPENROUTER_API_KEY is required.")
        return APIEmbeddingRetriever.load(index_dir, client=client, verbose=False)
    from dense_retriever import DenseRetriever

    return DenseRetriever.load(index_dir, verbose=False)


def wrap_method(base, method: str, client, model: str):
    """Wrap the base dense retriever for the chosen retrieval method."""
    if method == "dense":
        return base
    if method == "hybrid":
        from hybrid_retriever import HybridRetriever

        return HybridRetriever(base).index(base.chunks, verbose=False)
    if method == "reranked":
        from llm_reranker import LLMReranker

        if client is None:
            raise SystemExit("--method reranked needs the LLM (OPENROUTER_API_KEY).")
        return LLMReranker(base, client, model)
    raise SystemExit(f"Unknown method {method!r}")


def ranked_indices(retriever, query: str, k: int) -> list[int]:
    """Top-k chunk indices, normalizing every retriever's return shape."""
    raw = retriever.retrieve(query, k=k)
    if isinstance(raw, tuple):
        return [int(i) for i in raw[1]]
    if raw and isinstance(raw[0], dict):
        return [int(r["chunk_idx"]) for r in raw]
    return [int(i) for i, _ in raw]


def ranked_chunks(retriever, query: str, k: int) -> list[tuple[dict, float]]:
    """Retrieve top-k as (chunk, score), normalizing every retriever return shape."""
    raw = retriever.retrieve(query, k=k)
    chunks = retriever.chunks
    out: list[tuple[dict, float]] = []
    if isinstance(raw, tuple):
        scores, indices = raw
        pairs = zip((float(s) for s in scores), (int(i) for i in indices))
    else:
        pairs = ((float(r.get("relevance_score", 0.0)), int(r["chunk_idx"])) for r in raw)
    for score, idx in pairs:
        if 0 <= idx < len(chunks):
            out.append((chunks[idx], score))
    return out[:k]


def _progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    )


def print_chunks(results: list[tuple[dict, float]]) -> None:
    table = Table(title=f"Top {len(results)} retrieved chunks", header_style="bold cyan")
    table.add_column("#", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Page", justify="right")
    table.add_column("Modality")
    table.add_column("Content")
    for rank, (chunk, score) in enumerate(results, 1):
        snippet = " ".join(chunk["content"].split())[:160]
        table.add_row(str(rank), f"{score:.3f}", str(chunk.get("page_number", "?")), chunk.get("modality", "text"), snippet)
    console.print(table)


def run_query(retriever, query: str, k: int, client, model: str, generate: bool, show_context: bool) -> None:
    """Retrieve (and optionally answer) one query, logging status throughout."""
    stages = 2 if generate else 1
    t0 = time.perf_counter()
    with _progress() as progress:
        task = progress.add_task("Retrieving", total=stages)
        results = ranked_chunks(retriever, query, k)
        progress.advance(task)
        log.info("Retrieved %d chunks in %.2fs", len(results), time.perf_counter() - t0)

        answer = None
        if generate:
            progress.update(task, description=f"Generating ({model})")
            from generator import generate_answer

            t1 = time.perf_counter()
            answer = generate_answer(query, [c for c, _ in results], client, model=model)
            progress.advance(task)
            log.info("Generated answer in %.2fs", time.perf_counter() - t1)

    if show_context or not generate:
        print_chunks(results)
    if answer is not None:
        console.print(Panel(answer, title="Answer", border_style="green"))


def load_grid_data() -> tuple[dict[str, list], dict[str, list]]:
    """Load the committed chunk sets and the synthetic QA set, keyed by chunk name."""
    import json

    qa_all = json.loads((ROOT / "synthetic_qa.json").read_text())
    qa_by: dict[str, list] = {name: [] for name in GRID_CHUNKS}
    for q in qa_all:
        name = STRATEGY_TO_CHUNK.get(q.get("chunk_strategy"))
        if name:
            qa_by[name].append(q)
    chunk_by = {name: json.loads((ROOT / f"chunks_{name}.json").read_text()) for name in GRID_CHUNKS}
    return chunk_by, qa_by


def evaluate_cell(retriever, qa: list[dict], k: int) -> dict:
    """Aggregate IR metrics + mean latency for one retriever over its QA set."""
    from metrics import ir_metrics

    agg = {"recall": 0.0, "precision": 0.0, "mrr": 0.0, "map": 0.0, "ndcg": 0.0}
    total_time = 0.0
    for q in qa:
        gold = retriever._chunk_id_to_idx.get(q["chunk_id"], -1)
        t0 = time.perf_counter()
        ranked = ranked_indices(retriever, q["question"], k)
        total_time += time.perf_counter() - t0
        m = ir_metrics(ranked, [gold], k)
        for key in agg:
            agg[key] += m[key]
    n = max(len(qa), 1)
    return {
        "recall_at_k": agg["recall"] / n,
        "precision_at_k": agg["precision"] / n,
        "mrr": agg["mrr"] / n,
        "map": agg["map"] / n,
        "ndcg": agg["ndcg"] / n,
        "avg_latency_ms": 1000 * total_time / n,
    }


def run_grid(client, embeds: list[str], methods: list[str], k: int, model: str, out_path: Path) -> list[dict]:
    """Run the chunking × embedding × method grid, print a Rich table, and save a CSV."""
    from hybrid_retriever import HybridRetriever
    from keyword_retriever import KeywordRetriever
    from llm_reranker import LLMReranker
    from reporting import print_results

    chunk_by, qa_by = load_grid_data()
    rows: list[dict] = []
    total = len(GRID_CHUNKS) * len(embeds) * len(methods)
    log.info("Running %d experiments (%d chunkings × %d embeds × %d methods)", total, len(GRID_CHUNKS), len(embeds), len(methods))

    with _progress() as progress:
        task = progress.add_task("Grid", total=total)
        for chunk_name in GRID_CHUNKS:
            chunks, qa = chunk_by[chunk_name], qa_by[chunk_name]
            keyword = KeywordRetriever().index(chunks, verbose=False)
            keyword_metrics = None
            for embed in embeds:
                index_dir = ROOT / f"index_{chunk_name}_{embed}"
                base = None
                for method in methods:
                    progress.update(task, description=f"{chunk_name}/{embed}/{method}")
                    if method == "keyword":
                        if keyword_metrics is None:
                            keyword_metrics = evaluate_cell(keyword, qa, k)
                        metrics = keyword_metrics
                    else:
                        if base is None:
                            if not (index_dir / "index.faiss").exists():
                                log.warning("Missing %s — skipping", index_dir.name)
                                progress.advance(task)
                                continue
                            base = load_base_retriever(index_dir, client)
                        if method == "dense":
                            retr = base
                        elif method == "hybrid":
                            retr = HybridRetriever(base).index(chunks, verbose=False)
                        elif method == "reranked":
                            retr = LLMReranker(base, client, model, n_candidates=15)
                        else:
                            log.warning("Unknown method %r — skipping", method)
                            progress.advance(task)
                            continue
                        metrics = evaluate_cell(retr, qa, k)
                    rows.append({"chunking": chunk_name, "embedding": embed, "method": method, **metrics})
                    log.info(
                        "%-8s %-22s %-9s recall@%d=%.3f  ndcg=%.3f", chunk_name, embed, method, k, metrics["recall_at_k"], metrics["ndcg"]
                    )
                    progress.advance(task)

    if not rows:
        console.print("[yellow]No experiments ran (missing indexes?).[/yellow]")
        return rows

    print_results(rows, title=f"Retrieval grid · {len(rows)} experiments · @K={k}")
    best = max(rows, key=lambda r: r["recall_at_k"])
    console.print(
        Panel(
            f"recall@{k} = [bold green]{best['recall_at_k']:.3f}[/bold green]  "
            f"({best['chunking']} · {best['embedding']} · {best['method']})",
            title="Best configuration",
            border_style="green",
        )
    )
    try:
        import pandas as pd

        pd.DataFrame(rows).to_csv(out_path, index=False)
        log.info("Wrote %d rows to %s", len(rows), out_path)
    except Exception as e:
        log.warning("Could not write CSV (%s)", e)
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Query the RAG pipeline from the CLI.")
    parser.add_argument("query", nargs="*", help="Question to ask; omit for an interactive REPL.")
    parser.add_argument("--index", help="Index dir name or path (default: first available).")
    parser.add_argument("--list-indexes", action="store_true", help="List saved indexes and exit.")
    parser.add_argument("--method", choices=["dense", "hybrid", "reranked"], default="dense")
    parser.add_argument("-k", "--top-k", type=int, default=5, help="Chunks to retrieve (default 5).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Generation/rerank model id.")
    parser.add_argument("--retrieve-only", action="store_true", help="Skip the LLM answer.")
    parser.add_argument("--show-context", action="store_true", help="Also print chunks when generating.")

    grid = parser.add_argument_group("grid experiment")
    grid.add_argument("--grid", action="store_true", help="Run the chunking × embedding × method benchmark grid.")
    grid.add_argument("--embeds", help=f"Comma list of embed sizes (default: {','.join(GRID_EMBEDS)}).")
    grid.add_argument("--grid-methods", help="Comma list of methods (default: keyword,dense,hybrid).")
    grid.add_argument("--reranked", action="store_true", help="Add the LLM reranker as a grid method.")
    grid.add_argument("--grid-out", default="grid_results.csv", help="CSV path for grid results.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    if args.list_indexes:
        list_indexes()
        return

    if args.grid:
        embeds = [e.strip() for e in args.embeds.split(",")] if args.embeds else list(GRID_EMBEDS)
        methods = [m.strip() for m in args.grid_methods.split(",")] if args.grid_methods else ["keyword", "dense", "hybrid"]
        if args.reranked and "reranked" not in methods:
            methods.append("reranked")
        needs_client = any(API_INDEX_MARKER in e for e in embeds) or "reranked" in methods
        client = make_client() if needs_client else None
        run_grid(client, embeds, methods, args.top_k, args.model, ROOT / args.grid_out)
        return

    generate = not args.retrieve_only
    needs_client = generate or args.method == "reranked"
    index_dir = resolve_index(args.index)
    if API_INDEX_MARKER in index_dir.name:
        needs_client = True

    try:
        client = make_client() if needs_client else None
    except SystemExit as e:
        if generate:
            log.warning("%s — falling back to --retrieve-only.", e)
            generate, client = False, None
        else:
            raise

    console.print(
        Panel(
            f"index: [bold]{index_dir.name}[/bold]   method: [bold]{args.method}[/bold]   "
            f"k: [bold]{args.top_k}[/bold]   generate: [bold]{generate}[/bold]"
            + (f"   model: [bold]{args.model}[/bold]" if generate or args.method == "reranked" else ""),
            title="RAG query",
            border_style="cyan",
        )
    )

    with console.status(f"Loading retriever ({index_dir.name})..."):
        base = load_base_retriever(index_dir, client)
        retriever = wrap_method(base, args.method, client, args.model)
    log.info("Loaded %d chunks from %s", len(base.chunks), index_dir.name)

    queries = [" ".join(args.query)] if args.query else []
    if queries:
        run_query(retriever, queries[0], args.top_k, client, args.model, generate, args.show_context)
        return

    console.print("[dim]Interactive mode — type a question, or 'quit' to exit.[/dim]")
    while True:
        try:
            q = console.input("[bold cyan]query>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not q or q.lower() in {"quit", "exit", ":q"}:
            break
        try:
            run_query(retriever, q, args.top_k, client, args.model, generate, args.show_context)
        except Exception:
            log.exception("Query failed")


if __name__ == "__main__":
    main()
