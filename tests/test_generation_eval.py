import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eval import GOLDEN_SET
from src.generate import generate_answer
from src.judge import judge_completeness_vs_golden, judge_faithfulness
from src.retrieval import retrieve

PRICE_INPUT_PER_MILLION = 1.0
PRICE_OUTPUT_PER_MILLION = 6.0
QUERY_TRUNCATE = 55
ANSWER_TRUNCATE = 150
DEBUG_QUERY = (
    "Quali informazioni deve fornire il titolare se raccoglie "
    "i dati direttamente dall'interessato?"
)


def truncate(text: str, max_len: int) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def estimate_cost(input_tokens: int, output_tokens: int) -> float:
    return (
        input_tokens * PRICE_INPUT_PER_MILLION
        + output_tokens * PRICE_OUTPUT_PER_MILLION
    ) / 1_000_000


def main() -> None:
    faithfulness_scores: list[int] = []
    completeness_scores: list[int] = []
    total_input_tokens = 0
    total_output_tokens = 0

    print(
        f"{'Query':<{QUERY_TRUNCATE}}  {'Faith':>5}  {'Compl':>5}  {'Answer (trunc)':<{ANSWER_TRUNCATE}}"
    )
    print("-" * (QUERY_TRUNCATE + ANSWER_TRUNCATE + 16))

    for item in GOLDEN_SET:
        query = item["query"]
        golden_chunk_ids = item["relevant_chunk_ids"]
        chunks = retrieve(query, top_k=5)

        generation = generate_answer(query, chunks)
        faithfulness = judge_faithfulness(query, generation["answer"], chunks)
        completeness = judge_completeness_vs_golden(
            query, generation["answer"], golden_chunk_ids
        )

        total_input_tokens += (
            generation["input_tokens"]
            + faithfulness["input_tokens"]
            + completeness["input_tokens"]
        )
        total_output_tokens += (
            generation["output_tokens"]
            + faithfulness["output_tokens"]
            + completeness["output_tokens"]
        )
        faithfulness_scores.append(faithfulness["score"])
        completeness_scores.append(completeness["score"])

        print(
            f"{truncate(query, QUERY_TRUNCATE):<{QUERY_TRUNCATE}}  "
            f"{faithfulness['score']:5d}  {completeness['score']:5d}  "
            f"{truncate(generation['answer'], ANSWER_TRUNCATE)}"
        )
        print(f"  Faith motivazione: {faithfulness['motivazione']}")
        print(f"  Compl motivazione: {completeness['motivazione']}")

        if query == DEBUG_QUERY:
            max_tokens_label = (
                str(generation["max_tokens"])
                if generation["max_tokens"] is not None
                else "nessun limite impostato"
            )
            print("\n--- DEBUG generazione (Art. 13, raccolta presso interessato) ---")
            print(f"max_tokens: {max_tokens_label}")
            print(f"finish_reason: {generation['finish_reason']}")
            print("answer (completa):")
            print(generation["answer"])
            print("--- fine DEBUG ---\n")

    mean_faithfulness = sum(faithfulness_scores) / len(faithfulness_scores)
    mean_completeness = sum(completeness_scores) / len(completeness_scores)
    total_cost = estimate_cost(total_input_tokens, total_output_tokens)

    print("-" * (QUERY_TRUNCATE + ANSWER_TRUNCATE + 16))
    print(f"Mean faithfulness: {mean_faithfulness:.2f}/5")
    print(f"Mean completeness vs golden: {mean_completeness:.2f}/5")
    print(f"Estimated total cost: ${total_cost:.6f}")


if __name__ == "__main__":
    main()
