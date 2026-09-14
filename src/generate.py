import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

SYSTEM_PROMPT = (
    "Rispondi alla domanda usando ESCLUSIVAMENTE le informazioni nel contesto fornito. "
    "Se il contesto non contiene la risposta, scrivi chiaramente che l'informazione "
    "non è presente nei documenti forniti. Non inventare informazioni. Cita tra "
    "parentesi quadre quale estratto numerato hai usato."
)

_client: OpenAI | None = None


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return _client


def _build_context(chunks: list[dict]) -> str:
    parts = []
    for index, chunk in enumerate(chunks, start=1):
        parts.append(f"[{index}] {chunk['chunk_text']}")
    return "\n\n".join(parts)


def generate_answer(
    query: str,
    chunks: list[dict],
    model: str = "gpt-5.6-luna",
    max_tokens: int | None = None,
) -> dict:
    context = _build_context(chunks)
    user_message = f"Contesto:\n{context}\n\nDomanda: {query}"

    request_kwargs: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    }
    if max_tokens is not None:
        request_kwargs["max_tokens"] = max_tokens

    response = _get_client().chat.completions.create(**request_kwargs)

    usage = response.usage
    choice = response.choices[0]
    return {
        "answer": choice.message.content or "",
        "input_tokens": usage.prompt_tokens if usage else 0,
        "output_tokens": usage.completion_tokens if usage else 0,
        "finish_reason": choice.finish_reason or "",
        "max_tokens": max_tokens,
    }
