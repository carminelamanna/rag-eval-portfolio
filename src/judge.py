import json
import os

from dotenv import load_dotenv
from openai import OpenAI

from src.storage import _get_client

load_dotenv()

COLLECTION_NAME = "sample"

FAITHFULNESS_SYSTEM_PROMPT = (
    "Ti fornisco il CONTESTO usato per generare la risposta e la RISPOSTA stessa. "
    "Valuta SOLO se la risposta è fedele al contesto fornito: non deve contenere "
    "affermazioni che contraddicono o non sono supportate dal contesto. "
    "NON valutare se la risposta è completa rispetto alla tua conoscenza generale "
    "del GDPR — valuta esclusivamente la fedeltà al contesto dato. "
    "Se la risposta dice esplicitamente che l'informazione non è nel contesto, "
    "questo è corretto e va premiato, non penalizzato. "
    'Scala 1-5, output JSON {"score": int, "motivazione": str}.'
)

COMPLETENESS_SYSTEM_PROMPT = (
    "Ti fornisco un TESTO DI RIFERIMENTO (non tutto il GDPR, solo questo estratto) "
    "e una RISPOSTA. Valuta se la risposta copre le informazioni rilevanti presenti "
    "nel testo di riferimento, ignorando qualunque cosa il GDPR dica altrove. "
    'Scala 1-5, output JSON {"score": int, "motivazione": str}.'
)

_client: OpenAI | None = None


def _get_openai_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return _client


def _build_numbered_context(chunks: list[dict]) -> str:
    parts = []
    for index, chunk in enumerate(chunks, start=1):
        parts.append(f"[{index}] {chunk['chunk_text']}")
    return "\n\n".join(parts)


def _judge_json(system_prompt: str, user_message: str, model: str) -> dict:
    response = _get_openai_client().chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        response_format={"type": "json_object"},
    )

    usage = response.usage
    content = response.choices[0].message.content or ""

    try:
        parsed = json.loads(content)
        score = int(parsed.get("score", 0))
        motivazione = str(parsed.get("motivazione", ""))
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        score = 0
        motivazione = f"Errore nel parsing JSON: {exc}"

    return {
        "score": score,
        "motivazione": motivazione,
        "input_tokens": usage.prompt_tokens if usage else 0,
        "output_tokens": usage.completion_tokens if usage else 0,
    }


def judge_faithfulness(
    query: str,
    answer: str,
    context_chunks: list[dict],
    model: str = "gpt-5.6-luna",
) -> dict:
    context = _build_numbered_context(context_chunks)
    user_message = (
        f"Domanda:\n{query}\n\n"
        f"Contesto:\n{context}\n\n"
        f"Risposta da valutare:\n{answer}"
    )
    return _judge_json(FAITHFULNESS_SYSTEM_PROMPT, user_message, model)


def judge_completeness_vs_golden(
    query: str,
    answer: str,
    golden_chunk_ids: list[str],
    model: str = "gpt-5.6-luna",
) -> dict:
    collection = _get_client().get_or_create_collection(COLLECTION_NAME)
    data = collection.get(ids=golden_chunk_ids)
    reference_text = "\n\n".join(data.get("documents", []))

    user_message = (
        f"Domanda:\n{query}\n\n"
        f"Testo di riferimento:\n{reference_text}\n\n"
        f"Risposta da valutare:\n{answer}"
    )
    return _judge_json(COMPLETENESS_SYSTEM_PROMPT, user_message, model)
