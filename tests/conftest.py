from pathlib import Path

import pytest

from rag_service.chunking import load_corpus
from rag_service.retrieval import HybridRetriever

CORPUS = Path(__file__).parent.parent / "corpus"


@pytest.fixture(scope="session")
def retriever(tmp_path_factory) -> HybridRetriever:
    r = HybridRetriever(tmp_path_factory.mktemp("chroma"))
    r.index(load_corpus(CORPUS))
    return r
