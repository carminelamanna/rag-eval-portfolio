import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval import (
    GOLDEN_SET,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.retrieval import retrieve, retrieve_with_rerank

QUERY_TRUNCATE = 55
RESPONSABILIZZAZIONE_QUERY = "Che cosa deve comprovare il titolare del trattamento?"


def truncate(text: str, max_len: int = QUERY_TRUNCATE) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def compute_metrics(results: list[dict], relevant_ids: list[str]) -> dict[str, float]:
    retrieved_ids = [result["metadata"]["chunk_id"] for result in results]
    return {
        "p3": precision_at_k(retrieved_ids, relevant_ids, 3),
        "r3": recall_at_k(retrieved_ids, relevant_ids, 3),
        "p5": precision_at_k(retrieved_ids, relevant_ids, 5),
        "r5": recall_at_k(retrieved_ids, relevant_ids, 5),
        "rr": reciprocal_rank(retrieved_ids, relevant_ids),
    }


def print_table(title: str, rows: list[dict[str, float | str]]) -> None:
    print(f"\n{title}")
    print(
        f"{'Query':<{QUERY_TRUNCATE}}  {'P@3':>6}  {'R@3':>6}  {'P@5':>6}  {'R@5':>6}  {'RR':>6}"
    )
    print("-" * (QUERY_TRUNCATE + 38))

    for row in rows:
        print(
            f"{row['query']:<{QUERY_TRUNCATE}}  "
            f"{row['p3']:6.3f}  {row['r3']:6.3f}  {row['p5']:6.3f}  "
            f"{row['r5']:6.3f}  {row['rr']:6.3f}"
        )

    count = len(rows)
    mean_p3 = sum(row["p3"] for row in rows) / count
    mean_r3 = sum(row["r3"] for row in rows) / count
    mean_p5 = sum(row["p5"] for row in rows) / count
    mean_r5 = sum(row["r5"] for row in rows) / count
    mrr = sum(row["rr"] for row in rows) / count

    print("-" * (QUERY_TRUNCATE + 38))
    print(
        f"{'MEAN':<{QUERY_TRUNCATE}}  {mean_p3:6.3f}  {mean_r3:6.3f}  "
        f"{mean_p5:6.3f}  {mean_r5:6.3f}  {mrr:6.3f}"
    )


def evaluate_golden_set(
    retrieve_fn,
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []

    for item in GOLDEN_SET:
        query = item["query"]
        relevant_ids = item["relevant_chunk_ids"]
        results = retrieve_fn(query)
        metrics = compute_metrics(results, relevant_ids)
        rows.append({"query": truncate(query), **metrics})

    return rows


def main() -> None:
    baseline_rows = evaluate_golden_set(lambda query: retrieve(query, top_k=5))
    reranked_rows = evaluate_golden_set(retrieve_with_rerank)

    print_table("BASELINE (retrieve, top_k=5)", baseline_rows)
    print_table("RERANKED (retrieve_with_rerank, initial_k=8, final_k=5)", reranked_rows)

    reranked_results = retrieve_with_rerank(RESPONSABILIZZAZIONE_QUERY)
    rank1_id = reranked_results[0]["metadata"]["chunk_id"] if reranked_results else "N/A"
    check_pass = rank1_id == "sample.txt_1"
    status = "PASS" if check_pass else "FAIL"
    print(
        f"\nCHECK responsabilizzazione: rank1={rank1_id}  {status}"
    )


if __name__ == "__main__":
    main()
