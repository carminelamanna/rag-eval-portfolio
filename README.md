# RAG Eval Portfolio

A retrieval-augmented generation (RAG) pipeline built from scratch, with an evaluation harness that measures every stage instead of eyeballing answers.

Corpus: public Italian legal text (an excerpt of GDPR articles, Italian version).

## Pipeline

load → fixed-size chunking (500 chars, 50 overlap) → multilingual embeddings (`paraphrase-multilingual-MiniLM-L12-v2`, normalized) → ChromaDB → top-k retrieval → optional cross-encoder reranking (`mmarco-mMiniLMv2`) → answer generation with numbered citations → evaluation

Each stage is a small module in `src/`: loader, chunking, embedding, storage, retrieval, rerank, generate, judge, eval, timing.

## Evaluation

- **Retrieval**: hand-labeled golden set (7 queries with relevant chunk ids), Precision@3/5, Recall@3/5, MRR. Baseline vs reranked.
- **Generation**: two LLM-as-judge prompts with JSON output. Faithfulness to the retrieved context (1–5) and completeness against the golden chunks (1–5). An answer that says "not in the context" is rewarded, not penalized.
- **Cost and latency**: time per stage (embedding, vector query, rerank) and token usage for cost estimates.

## Results

Raw outputs of the last run are in [`results/`](results/).

| Setting | MRR | Recall@5 | Retrieval latency |
|---|---|---|---|
| Baseline (top 5) | 0.857 | 0.929 | ~19 ms |
| Rerank (8 → 5) | 1.000 | 0.810 | ~53 ms |

Reranking puts a relevant chunk first on every query, but it drops recall on queries whose answer spans several chunks, at about 2.8× the latency. On this corpus the baseline is the better default for multi-chunk questions; reranking pays off when the first hit is what matters.

Generation: faithfulness 4.86/5, completeness 4.00/5 (mean of 7 queries, about $0.04 per full run). The judge is not deterministic: completeness was 4.43 on an earlier run. The lowest completeness score comes from a query whose answer spans three chunks, the same failure mode seen in retrieval.

## Limitations

- The golden set is tiny (7 queries, ~9 chunks): the numbers show the method, not statistical significance.
- Character-based chunking cuts articles mid-sentence.
- A single LLM judge, not yet calibrated against human labels, with run-to-run variance.
- `tests/` holds runnable evaluation scripts, not unit tests yet.

## Run it

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                    # add OPENAI_API_KEY (needed only for generation and judging)
python tests/test_ingestion_manual.py   # build the vector store
python tests/test_eval.py               # retrieval metrics, baseline vs rerank
python tests/test_timing.py             # latency per stage
python tests/test_generation_eval.py    # LLM-as-judge scores and cost
```

## Next

Docker and CI, a larger golden set, structure-aware chunking (split on articles), then an agent layer with MCP on top of the retriever.

## License

MIT
