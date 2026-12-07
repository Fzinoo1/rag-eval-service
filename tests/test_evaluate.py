from rag_service.answering import ExtractiveAnswerer
from rag_service.evaluate import (
    Case,
    fact_recall,
    hit_at_k,
    lexical_faithfulness,
    reciprocal_rank,
    run,
)
from rag_service.retrieval import Hit


def _hit(text: str) -> Hit:
    return Hit("c", "d", "t", "s", text, 1.0, 0, 0)


def test_retrieval_metrics():
    assert hit_at_k("a", ["b", "a"]) is True
    assert reciprocal_rank("a", ["b", "a"]) == 0.5
    assert reciprocal_rank("z", ["b", "a"]) == 0.0


def test_fact_recall():
    assert fact_recall("The cap is five weeks' rent.", ["five weeks", "30 days"]) == 0.5
    assert fact_recall("anything", []) is None


def test_lexical_faithfulness_rewards_grounded_sentences():
    ctx = [_hit("Deposits must be protected within 30 days in an approved scheme.")]
    grounded = "Deposits must be protected within 30 days. [1]"
    invented = "The landlord owes you a free holiday in Spain."
    assert lexical_faithfulness(grounded, ctx) == 1.0
    assert lexical_faithfulness(invented, ctx) == 0.0


def test_run_end_to_end_offline(retriever):
    cases = [
        Case("in", "How long to protect a deposit?", "deposits", ["30 days"]),
        Case("out", "Who won the Premier League?", None, []),
    ]
    results, summary = run(cases, retriever, ExtractiveAnswerer(), k=4)
    assert summary["hit@4"] == 1.0
    assert summary["fact_recall"] == 1.0
    assert results[0].faithfulness == 1.0  # extraction is grounded by construction
    assert summary["n_out_of_scope"] == 1
