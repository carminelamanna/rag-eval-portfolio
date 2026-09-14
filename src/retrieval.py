from src.embedding import embed_chunks
from src.rerank import rerank
from src.storage import _get_client
from src.timing import Timer

COLLECTION_NAME = "sample"


def retrieve(query: str, top_k: int = 5) -> list[dict]:
    query_embedding = embed_chunks([query])[0]
    collection = _get_client().get_or_create_collection(COLLECTION_NAME)
    results = collection.query(query_embeddings=[query_embedding], n_results=top_k)

    documents = results.get("documents", [[]])[0]
    distances = results.get("distances", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    ranked_results: list[dict] = []
    for rank, (document, distance, metadata) in enumerate(
        zip(documents, distances, metadatas), start=1
    ):
        # On unit-norm vectors, ||a-b||^2 = 2 - 2*cos(a,b), so similarity = 1 - distance/2
        # is valid only because normalize_embeddings=True is guaranteed upstream in embedding.py.
        # If the embedding model changes in the future, verify that normalization still holds.
        similarity = 1 - distance / 2

        ranked_results.append(
            {
                "rank": rank,
                "chunk_text": document,
                "distance": distance,
                "similarity": similarity,
                "metadata": metadata or {},
            }
        )

    return ranked_results


def retrieve_with_rerank(
    query: str, initial_k: int = 8, final_k: int = 5
) -> list[dict]:
    candidates = retrieve(query, top_k=initial_k)
    return rerank(query, candidates, top_k=final_k)


def retrieve_with_timing(
    query: str, top_k: int = 5
) -> tuple[list[dict], dict[str, float]]:
    with Timer() as embedding_timer:
        query_embedding = embed_chunks([query])[0]

    collection = _get_client().get_or_create_collection(COLLECTION_NAME)
    with Timer() as chroma_timer:
        results = collection.query(
            query_embeddings=[query_embedding], n_results=top_k
        )

    documents = results.get("documents", [[]])[0]
    distances = results.get("distances", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    ranked_results: list[dict] = []
    for rank, (document, distance, metadata) in enumerate(
        zip(documents, distances, metadatas), start=1
    ):
        similarity = 1 - distance / 2

        ranked_results.append(
            {
                "rank": rank,
                "chunk_text": document,
                "distance": distance,
                "similarity": similarity,
                "metadata": metadata or {},
            }
        )

    timings = {
        "embedding_ms": embedding_timer.elapsed_ms,
        "chroma_query_ms": chroma_timer.elapsed_ms,
    }
    return ranked_results, timings


def retrieve_with_rerank_and_timing(
    query: str, initial_k: int = 8, final_k: int = 5
) -> tuple[list[dict], dict[str, float]]:
    candidates, timings = retrieve_with_timing(query, top_k=initial_k)

    with Timer() as rerank_timer:
        reranked = rerank(query, candidates, top_k=final_k)

    timings["rerank_ms"] = rerank_timer.elapsed_ms
    return reranked, timings
