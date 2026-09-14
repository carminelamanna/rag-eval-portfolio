import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval import GOLDEN_SET
from src.retrieval import retrieve_with_rerank_and_timing, retrieve_with_timing


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def print_baseline_table(rows: list[dict[str, float]]) -> None:
    print("\nBASELINE (retrieve_with_timing)")
    print(f"{'Phase':<20}  {'Mean (ms)':>10}")
    print("-" * 32)
    print(f"{'embedding_ms':<20}  {mean([r['embedding_ms'] for r in rows]):10.2f}")
    print(f"{'chroma_query_ms':<20}  {mean([r['chroma_query_ms'] for r in rows]):10.2f}")
    print(f"{'total_ms':<20}  {mean([r['total_ms'] for r in rows]):10.2f}")


def print_reranked_table(rows: list[dict[str, float]]) -> None:
    print("\nRERANKED (retrieve_with_rerank_and_timing)")
    print(f"{'Phase':<20}  {'Mean (ms)':>10}")
    print("-" * 32)
    print(f"{'embedding_ms':<20}  {mean([r['embedding_ms'] for r in rows]):10.2f}")
    print(f"{'chroma_query_ms':<20}  {mean([r['chroma_query_ms'] for r in rows]):10.2f}")
    print(f"{'rerank_ms':<20}  {mean([r['rerank_ms'] for r in rows]):10.2f}")
    print(f"{'total_ms':<20}  {mean([r['total_ms'] for r in rows]):10.2f}")


def main() -> None:
    warmup_query = GOLDEN_SET[0]["query"]
    retrieve_with_rerank_and_timing(warmup_query)

    baseline_rows: list[dict[str, float]] = []
    reranked_rows: list[dict[str, float]] = []

    for item in GOLDEN_SET:
        query = item["query"]

        _, baseline_timings = retrieve_with_timing(query, top_k=5)
        baseline_rows.append(
            {
                **baseline_timings,
                "total_ms": baseline_timings["embedding_ms"]
                + baseline_timings["chroma_query_ms"],
            }
        )

        _, reranked_timings = retrieve_with_rerank_and_timing(query)
        reranked_rows.append(
            {
                **reranked_timings,
                "total_ms": reranked_timings["embedding_ms"]
                + reranked_timings["chroma_query_ms"]
                + reranked_timings["rerank_ms"],
            }
        )

    print_baseline_table(baseline_rows)
    print_reranked_table(reranked_rows)


if __name__ == "__main__":
    main()
