from __future__ import annotations

from typing import Any, Iterable, Sequence

from rich.console import Console
from rich.table import Table

from models import PipelineConfig

_console = Console()

_METRIC_KEYS = [
    ("recall_at_k", "Recall@K"),
    ("precision_at_k", "Precision@K"),
    ("mrr", "MRR"),
    ("map", "MAP"),
    ("ndcg", "NDCG@K"),
    ("avg_latency_ms", "ms/query"),
]


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def results_table(
    rows: Sequence[dict[str, Any]],
    title: str = "Retrieval evaluation grid",
    id_columns: Iterable[str] = ("chunking", "embedding", "method"),
) -> Table:
    id_cols = [c for c in id_columns if any(c in r for r in rows)]
    metric_cols = [(k, label) for k, label in _METRIC_KEYS if any(k in r for r in rows)]
    lower_is_better = {"avg_latency_ms"}

    table = Table(title=title, header_style="bold cyan", expand=False)
    for c in id_cols:
        table.add_column(c.capitalize(), style="white", no_wrap=True)
    for _, label in metric_cols:
        table.add_column(label, justify="right")

    best = {}
    for key, _ in metric_cols:
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        if vals:
            best[key] = min(vals) if key in lower_is_better else max(vals)

    for r in rows:
        cells = [str(r.get(c, "")) for c in id_cols]
        for key, _ in metric_cols:
            val = r.get(key, "")
            text = _fmt(val)
            if key in best and val == best[key]:
                text = f"[bold green]{text}[/bold green]"
            cells.append(text)
        table.add_row(*cells)
    return table


def print_results(rows: Sequence[dict[str, Any]], **kwargs: Any) -> None:
    _console.print(results_table(rows, **kwargs))


def print_config(config: PipelineConfig) -> None:
    table = Table(title="Pipeline configuration", header_style="bold magenta", show_header=False)
    table.add_column("Setting", style="bold")
    table.add_column("Value")
    table.add_row("chunk strategy", f"{config.chunk_strategy} (max {config.max_chunk_length} chars)")
    table.add_row("semantic threshold", str(config.semantic_threshold))
    table.add_row("embedding", f"{config.embedding.name} [{config.embedding.provider}]")
    table.add_row("retrieval", f"{config.retrieval.method} @k={config.retrieval.k}")
    table.add_row("eval sample", f"{config.sample_size} chunks × {len(config.difficulties)} difficulties")
    _console.print(table)
