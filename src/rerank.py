from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

_model: CrossEncoder | None = None


def _get_model() -> CrossEncoder:
    global _model
    if _model is None:
        _model = CrossEncoder(MODEL_NAME)
    return _model


def rerank(query: str, candidates: list[dict], top_k: int = 5) -> list[dict]:
    if not candidates:
        return []

    model = _get_model()
    pairs = [(query, candidate["chunk_text"]) for candidate in candidates]
    scores = model.predict(pairs)

    scored_candidates = [
        {**candidate, "rerank_score": float(score)}
        for candidate, score in zip(candidates, scores)
    ]
    scored_candidates.sort(key=lambda item: item["rerank_score"], reverse=True)
    reranked = scored_candidates[:top_k]

    for rank, candidate in enumerate(reranked, start=1):
        candidate["rank"] = rank

    return reranked
