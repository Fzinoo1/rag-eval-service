import pytest

from rag_service.embeddings import HashedTfidfEmbedder


def test_embedder_is_deterministic_and_normalised():
    e = HashedTfidfEmbedder(dim=512)
    a, b = (
        e.embed_one("deposit protected within 30 days"),
        e.embed_one("deposit protected within 30 days"),
    )
    assert (a == b).all()
    assert abs(float(a @ a) - 1.0) < 1e-5


@pytest.mark.parametrize(
    "question,expected_doc",
    [
        ("How long to protect a deposit?", "deposits"),
        ("how often must gas appliances be checked", "safety"),
        ("minimum bedroom size HMO", "hmo"),
        ("can the landlord change the locks", "eviction"),
    ],
)
def test_hybrid_search_finds_the_right_document(retriever, question, expected_doc):
    hits = retriever.search(question, k=3)
    assert hits and hits[0].doc_id == expected_doc


def test_hits_report_which_retriever_found_them(retriever):
    hits = retriever.search("How much notice before entering the property?", k=4)
    assert any(h.dense_rank is not None for h in hits)
    assert any(h.sparse_rank is not None for h in hits)


def test_fusion_scores_descend(retriever):
    scores = [h.score for h in retriever.search("rent increase tribunal", k=5)]
    assert scores == sorted(scores, reverse=True)
