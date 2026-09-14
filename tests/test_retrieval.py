import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval import retrieve

QUERIES = [
    "Quali sono gli obblighi previsti dal regolamento?",
    "Quando il trattamento è lecito?",
    "Che cosa deve comprovare il titolare del trattamento?",
    "Quali informazioni deve fornire il titolare quando raccoglie i dati?",
    "Quali informazioni spettano all'interessato se i dati non sono raccolti presso di lui?",
]

TRUNCATE_AT = 160


def truncate(text: str, max_len: int = TRUNCATE_AT) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def main() -> None:
    for query in QUERIES:
        print(f"\nQuery: {query}")
        results = retrieve(query)

        print(f"Results: {len(results)}")
        for result in results:
            print(f"\n--- Rank {result['rank']} ---")
            print(f"Distance: {result['distance']:.4f}")
            print(f"Similarity: {result['similarity']:.4f}")
            print(f"Metadata: {result['metadata']}")
            print(f"Chunk: {truncate(result['chunk_text'])}")


if __name__ == "__main__":
    main()
