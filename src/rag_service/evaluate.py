"""Evaluation harness.

    rag-eval                      # offline: extractive answerer, lexical faithfulness
    rag-eval --judge              # adds an LLM-as-judge faithfulness score (needs API key)

Metrics
-------
Retrieval
  hit@k        expected document appears in the top-k retrieved chunks' documents
  mrr          1 / rank of the first chunk from the expected document
Answer
  fact_recall  share of gold key-phrases present in the answer (correctness proxy)
  faithfulness share of answer sentences whose content words are >= 60% covered by the
               retrieved context (lexical grounding proxy; cheap, deterministic)
  judge        optional 1-5 LLM rating of whether every claim is supported by the sources
Abstention
  abstain_acc  for out-of-scope questions, did the system abstain?
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

from dotenv import load_dotenv

from rag_service.answering import Answerer, ClaudeAnswerer, ExtractiveAnswerer
from rag_service.embeddings import tokenize
from rag_service.retrieval import Hit, HybridRetriever

CITATION = re.compile(r"\s*\[\d+\]")


@dataclass
class Case:
    id: str
    question: str
    expected_doc: str | None  # None => out of scope, should abstain
    key_phrases: list[str]


@dataclass
class Result:
    id: str
    question: str
    expected_doc: str | None
    retrieved_docs: list[str]
    hit: bool | None
    reciprocal_rank: float | None
    answer: str
    abstained: bool
    fact_recall: float | None
    faithfulness: float | None
    judge: int | None
    abstain_correct: bool | None


def load_cases(path: Path) -> list[Case]:
    cases = []
    for line in path.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            cases.append(
                Case(d["id"], d["question"], d.get("expected_doc"), d.get("key_phrases", []))
            )
    return cases


# ---- metric functions (pure, unit-tested) ------------------------------------------


def hit_at_k(expected: str, retrieved_docs: list[str]) -> bool:
    return expected in retrieved_docs


def reciprocal_rank(expected: str, retrieved_docs: list[str]) -> float:
    for i, d in enumerate(retrieved_docs):
        if d == expected:
            return 1.0 / (i + 1)
    return 0.0


def fact_recall(answer: str, key_phrases: list[str]) -> float | None:
    if not key_phrases:
        return None
    a = answer.lower()
    return sum(1 for p in key_phrases if p.lower() in a) / len(key_phrases)


def lexical_faithfulness(answer: str, hits: list[Hit], threshold: float = 0.6) -> float | None:
    context = set(tokenize(" ".join(h.text for h in hits)))
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", CITATION.sub("", answer)) if s.strip()]
    if not sentences:
        return None
    supported = 0
    for s in sentences:
        toks = set(tokenize(s))
        if not toks:
            continue
        if len(toks & context) / len(toks) >= threshold:
            supported += 1
    return supported / len(sentences)


def llm_judge(question: str, answer: str, hits: list[Hit], model: str) -> int:
    from anthropic import Anthropic

    sources = "\n\n".join(f"[{i + 1}] {h.text}" for i, h in enumerate(hits))
    prompt = (
        "You are grading a retrieval-augmented answer for faithfulness.\n"
        "Score 5 if every claim in the answer is directly supported by the sources, 3 if it is "
        "mostly supported with minor unsupported detail, 1 if it contains claims the sources do "
        "not support. Reply with a single digit.\n\n"
        f"Sources:\n{sources}\n\nQuestion: {question}\n\nAnswer: {answer}"
    )
    msg = Anthropic().messages.create(
        model=model, max_tokens=5, temperature=0, messages=[{"role": "user", "content": prompt}]
    )
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    m = re.search(r"[1-5]", text)
    return int(m.group()) if m else 1


# ---- runner ------------------------------------------------------------------------


def run(
    cases: list[Case],
    retriever: HybridRetriever,
    answerer: Answerer,
    k: int = 4,
    judge_model: str | None = None,
) -> tuple[list[Result], dict]:
    results: list[Result] = []
    for c in cases:
        hits = retriever.search(c.question, k=k)
        docs = [h.doc_id for h in hits]
        ans = answerer.answer(c.question, hits)
        in_scope = c.expected_doc is not None
        results.append(
            Result(
                id=c.id,
                question=c.question,
                expected_doc=c.expected_doc,
                retrieved_docs=docs,
                hit=hit_at_k(c.expected_doc, docs) if in_scope else None,
                reciprocal_rank=reciprocal_rank(c.expected_doc, docs) if in_scope else None,
                answer=ans.text,
                abstained=ans.abstained,
                fact_recall=fact_recall(ans.text, c.key_phrases) if in_scope else None,
                faithfulness=lexical_faithfulness(ans.text, hits)
                if in_scope and not ans.abstained
                else None,
                judge=llm_judge(c.question, ans.text, hits, judge_model)
                if judge_model and in_scope and not ans.abstained
                else None,
                abstain_correct=ans.abstained if not in_scope else None,
            )
        )
    summary = summarise(results, k)
    return results, summary


def _mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 3) if xs else None


def summarise(results: list[Result], k: int) -> dict:
    in_scope = [r for r in results if r.expected_doc is not None]
    out_scope = [r for r in results if r.expected_doc is None]
    return {
        "n_in_scope": len(in_scope),
        "n_out_of_scope": len(out_scope),
        f"hit@{k}": _mean([r.hit for r in in_scope]),
        "mrr": _mean([r.reciprocal_rank for r in in_scope]),
        "fact_recall": _mean([r.fact_recall for r in in_scope]),
        "faithfulness": _mean([r.faithfulness for r in in_scope]),
        "judge": _mean([r.judge for r in in_scope]),
        "abstain_acc": _mean([r.abstain_correct for r in out_scope]),
        "false_abstain_rate": _mean([r.abstained for r in in_scope]),
    }


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    p = argparse.ArgumentParser()
    p.add_argument("--cases", default="eval/questions.jsonl")
    p.add_argument("--chroma", default=os.getenv("RAG_CHROMA_PATH", ".chroma"))
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--extractive", action="store_true", help="force the offline answerer")
    p.add_argument("--judge", action="store_true", help="add LLM-as-judge (needs API key)")
    p.add_argument("--out", default="eval/results/latest.json")
    a = p.parse_args(argv)

    use_claude = bool(os.getenv("ANTHROPIC_API_KEY")) and not a.extractive
    answerer: Answerer = ClaudeAnswerer() if use_claude else ExtractiveAnswerer()
    judge_model = os.getenv("RAG_MODEL", "claude-sonnet-5-5") if a.judge and use_claude else None

    retriever = HybridRetriever(a.chroma)
    if retriever.count() == 0:
        raise SystemExit("Index is empty. Run rag-ingest first.")
    results, summary = run(load_cases(Path(a.cases)), retriever, answerer, a.k, judge_model)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "answerer": "claude" if use_claude else "extractive",
                "summary": summary,
                "results": [asdict(r) for r in results],
            },
            indent=2,
        )
    )
    print(f"answerer: {'claude' if use_claude else 'extractive'}  k={a.k}")
    for key, val in summary.items():
        print(f"  {key:<20} {val}")
    misses = [r for r in results if r.hit is False]
    if misses:
        print("\nRetrieval misses:")
        for r in misses:
            print(f"  {r.id}: wanted {r.expected_doc}, got {r.retrieved_docs}")
    print(f"\nFull results: {out}")


if __name__ == "__main__":
    main()
