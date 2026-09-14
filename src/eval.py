GOLDEN_SET = [
    {
        "query": "Quali sono i principi applicabili al trattamento dei dati?",
        "relevant_chunk_ids": ["sample.txt_0", "sample.txt_1"],
    },
    {
        "query": "Che cosa deve comprovare il titolare del trattamento?",
        "relevant_chunk_ids": ["sample.txt_1"],
    },
    {
        "query": "Quando il trattamento è lecito?",
        "relevant_chunk_ids": ["sample.txt_1", "sample.txt_2"],
    },
    {
        "query": "In che forma deve essere fornita l'informativa all'interessato?",
        "relevant_chunk_ids": ["sample.txt_3", "sample.txt_4"],
    },
    {
        "query": "Il titolare può rifiutarsi di soddisfare una richiesta dell'interessato?",
        "relevant_chunk_ids": ["sample.txt_4", "sample.txt_5"],
    },
    {
        "query": "Quali informazioni deve fornire il titolare se raccoglie i dati direttamente dall'interessato?",
        "relevant_chunk_ids": ["sample.txt_5", "sample.txt_6", "sample.txt_7"],
    },
    {
        "query": "Quali informazioni deve fornire il titolare se i dati non sono raccolti presso l'interessato?",
        "relevant_chunk_ids": ["sample.txt_7", "sample.txt_8"],
    },
]


def precision_at_k(
    retrieved_ids: list[str], relevant_ids: list[str], k: int
) -> float:
    if k <= 0:
        return 0.0
    hits = set(retrieved_ids[:k]) & set(relevant_ids)
    return len(hits) / k


def recall_at_k(retrieved_ids: list[str], relevant_ids: list[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    hits = set(retrieved_ids[:k]) & set(relevant_ids)
    return len(hits) / len(relevant_ids)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    relevant = set(relevant_ids)
    for index, retrieved_id in enumerate(retrieved_ids):
        if retrieved_id in relevant:
            return 1.0 / (index + 1)
    return 0.0
