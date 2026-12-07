# RAG service with an evaluation harness

A retrieval-augmented question-answering service over a small corpus of UK private-renting
guidance, built to be **measured**, not just demoed. Hybrid retrieval (dense + BM25, fused
with reciprocal rank fusion), strict grounded generation with citations and abstention, a
FastAPI surface, and an eval harness that scores retrieval, correctness, faithfulness and
abstention on every CI run.

![CI](https://github.com/fzinoo1/rag-eval-service/actions/workflows/ci.yml/badge.svg)

```
corpus/*.md ──chunk──▶ Chroma (dense) ─┐
                     └▶ BM25 (sparse) ─┴─ RRF ──▶ top-k ──▶ answerer ──▶ answer + [citations]
                                                              │
eval/questions.jsonl ──▶ hit@k · MRR · fact recall · faithfulness · abstain accuracy
```

## Why this exists

Every RAG demo "works" on the three questions the author tried. This one has 26 questions
with expected sources and gold facts, four of which are deliberately out of scope, and a
command that prints the numbers. Change the chunk size, the fusion weights or the prompt and
you can see whether it got better or worse. That loop is the actual engineering work in RAG.

## Results (offline baseline, run in CI with no API key)

Extractive answerer, k = 4, hybrid retrieval, 34 chunks from 8 documents:

| Metric | Value | Meaning |
|---|---|---|
| hit@4 | **0.955** | 21 of 22 in-scope questions retrieve the right document |
| MRR | 0.856 | the right document is usually first or second |
| fact recall | 0.864 | share of gold facts present in the answer |
| faithfulness | 1.000 | extraction cannot invent; this is the floor Claude must match |
| abstain accuracy | 0.000 | the extractive baseline never abstains (see below) |
| false abstain rate | 0.000 | |

The one retrieval miss is q16 ("What EPC rating does a rental property need?"): the corpus
says "Energy Performance Certificate rated E" and never uses the token "EPC". A real embedding
model would bridge that; the hashed TF-IDF embedder used offline cannot. That is exactly the
kind of thing the harness is for.

**Abstention trade-off.** Raising the extractive answerer's overlap threshold from 1 to 2 lifts
abstain accuracy from 0.00 to 0.50 but drops fact recall from 0.864 to 0.727 and introduces
false abstentions on in-scope questions (0.09). The default keeps recall; the Claude answerer
is the one expected to abstain properly, because it is told to.

To get the Claude numbers (and an LLM-as-judge faithfulness score), set `ANTHROPIC_API_KEY`
and run `rag-eval --judge`. Results are written to `eval/results/`.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
rag-ingest                                  # 34 chunks -> .chroma
rag-eval                                    # offline numbers above
uvicorn rag_service.service:app --reload    # http://127.0.0.1:8000/docs

curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question":"How long does a landlord have to protect my deposit?"}' | jq
```

With `ANTHROPIC_API_KEY` in `.env`, `/ask` and `rag-eval` switch to Claude automatically.

## Design decisions

| Decision | Why |
|---|---|
| **Hybrid retrieval with RRF** rather than dense only | Renting guidance is full of exact terms ("section 13", "form 6A", "6.51 square metres"). BM25 nails those; dense catches paraphrase. RRF needs no score calibration between the two. Each hit reports its dense and sparse rank so you can see which retriever earned it. |
| **Section-level chunks that carry their heading path** | "Tenancy deposits > Cap on the amount: ..." is self-describing in the prompt and in citations. Long sections split on paragraphs with overlap. |
| **Pluggable embedder; offline default** | `HashedTfidfEmbedder` is deterministic, needs no download and no key, so tests and CI are fast and free. Swap in Voyage, OpenAI or sentence-transformers for production; retriever and service are unchanged. |
| **Strict grounding prompt with an exact abstain string** | Abstention is only measurable if it is a fixed string. The prompt forbids claims without a citation. |
| **Extractive answerer as a floor** | If the LLM scores below extraction on faithfulness, the prompt or retrieval is broken. It also makes the whole service runnable with zero credentials. |
| **Two faithfulness measures** | Lexical grounding is cheap and deterministic, so it runs on every CI build. LLM-as-judge is better but costs money and varies, so it is opt-in. |

## Tests

16 tests, under a second, no network: chunking (heading paths, overlap, unique ids),
embedder determinism, hybrid search hitting the right document, fusion ordering, every
metric function, an end-to-end offline eval run, and the API via `TestClient`.

## Layout

```
corpus/                 8 short guidance documents (original, simplified summaries)
eval/questions.jsonl    26 cases: 22 in scope with gold facts, 4 out of scope
src/rag_service/
  chunking.py           markdown -> Chunk
  embeddings.py         HashedTfidfEmbedder (fit/save/load IDF), tokenizer
  retrieval.py          Chroma + BM25 + RRF
  answering.py          ClaudeAnswerer, ExtractiveAnswerer, abstain contract
  evaluate.py           metrics and runner (rag-eval)
  service.py            FastAPI app
  ingest.py             rag-ingest
```

## What I would add for production

- A real embedding model and a re-ranker (cross-encoder) behind the same interface.
- Source freshness: documents carry an `updated` date and the answer surfaces it.
- Trace every request (query, hits, prompt, answer) to a store so eval cases can be mined
  from real usage.
- Per-document access control before retrieval, not after.

The corpus is a set of short, simplified summaries written for this project to exercise the
pipeline. It is not legal advice and is not a substitute for official guidance.
