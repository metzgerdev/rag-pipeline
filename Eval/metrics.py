import math
from dataclasses import dataclass, field
from typing import List


@dataclass
class QAPair:
    question: str
    answer_substring: str


@dataclass
class EvalResult:
    recall_at_1: float
    recall_at_3: float
    mrr: float
    failures: List[dict] = field(default_factory=list)

    def __str__(self) -> str:
        lines = [
            "Evaluation Metrics:",
            f"  Recall@1 : {self.recall_at_1:.2f}",
            f"  Recall@3 : {self.recall_at_3:.2f}",
            f"  MRR      : {self.mrr:.2f}",
            f"  Failures : {len(self.failures)}",
        ]
        return "\n".join(lines)


def evaluate_retrieval(qa_pairs: List[QAPair], top_indices_per_query: List[List[int]], chunks: List[str]) -> EvalResult:
    total = len(qa_pairs)
    r1 = r3 = mrr_total = 0
    failures = []

    for item, idx_list in zip(qa_pairs, top_indices_per_query):
        gold = item.answer_substring.lower()
        match_rank = None
        for rank, idx in enumerate(idx_list):
            if gold in chunks[idx].lower():
                match_rank = rank
                break

        if match_rank is not None:
            if match_rank == 0:
                r1 += 1
            r3 += 1
            mrr_total += 1 / (match_rank + 1)
        else:
            failures.append({"question": item.question, "expected": item.answer_substring, "retrieved": idx_list})

    return EvalResult(
        recall_at_1=r1 / total,
        recall_at_3=r3 / total,
        mrr=mrr_total / total,
        failures=failures,
    )


def ir_metrics(ranked_indices: List[int], relevant_indices: List[int], k: int) -> dict:
    rel = {i for i in relevant_indices if i >= 0}
    num_rel = len(rel)
    if num_rel == 0 or k <= 0:
        return {"recall": 0.0, "precision": 0.0, "mrr": 0.0, "map": 0.0, "ndcg": 0.0}

    topk = ranked_indices[:k]
    hits = sum(1 for i in topk if i in rel)
    recall = hits / num_rel
    precision = hits / k

    mrr = 0.0
    for rank, idx in enumerate(topk, start=1):
        if idx in rel:
            mrr = 1.0 / rank
            break

    num_hits = 0
    ap_sum = 0.0
    for rank, idx in enumerate(topk, start=1):
        if idx in rel:
            num_hits += 1
            ap_sum += num_hits / rank
    ap = ap_sum / min(num_rel, k)

    dcg = sum(1.0 / math.log2(rank + 1) for rank, idx in enumerate(topk, start=1) if idx in rel)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(num_rel, k) + 1))
    ndcg = dcg / idcg if idcg else 0.0

    return {"recall": recall, "precision": precision, "mrr": mrr, "map": ap, "ndcg": ndcg}
